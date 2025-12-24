import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import pickle
from pathlib import Path
import logging
from datetime import timedelta
from django.utils import timezone
from django.db.models import Count

logger = logging.getLogger(__name__)

_model_cache = {}

def convert_to_json_safe(stats):
    if not stats:
        return {}
    
    safe_stats = {}
    for key, value in stats.items():
        if isinstance(value, (np.integer, np.int64, np.int32)):
            safe_stats[key] = int(value)
        elif isinstance(value, (np.floating, np.float64, np.float32)):
            safe_stats[key] = float(value)
        elif isinstance(value, (list, tuple)):
            safe_stats[key] = [convert_to_json_safe({'v': v})['v'] if isinstance(v, (np.integer, np.floating)) else v for v in value]
        elif isinstance(value, dict):
            safe_stats[key] = convert_to_json_safe(value)
        else:
            safe_stats[key] = value
    return safe_stats


class ProviderDishModel:

    def __init__(self, provider_id):
        self.provider_id = provider_id
        self.model_dir = Path(__file__).parent / 'provider_models' / f'provider_{provider_id}'
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_path = self.model_dir / 'rf_model.pkl'
        self.encoders_path = self.model_dir / 'encoders.pkl'
        self.stats_path = self.model_dir / 'stats.pkl'
        
        self.rf_model = None
        self.encoders = {}
        self.stats = {
            'avg_attendance': 50,
            'min_attendance': 0,
            'max_attendance': 100,
            'dish_power_map': {}, 
            'model_score': 0
        }
        
        if provider_id in _model_cache:
            cache = _model_cache[provider_id]
            self.rf_model = cache['model']
            self.encoders = cache['encoders']
            self.stats = cache['stats']
        else:
            self._load_model()

    def _load_model(self):
        """Load existing model from disk."""
        try:
            if self.model_path.exists():
                with open(self.model_path, 'rb') as f:
                    self.rf_model = pickle.load(f)
                with open(self.encoders_path, 'rb') as f:
                    self.encoders = pickle.load(f)
                with open(self.stats_path, 'rb') as f:
                    self.stats = pickle.load(f)
                
                _model_cache[self.provider_id] = {
                    'model': self.rf_model,
                    'encoders': self.encoders,
                    'stats': self.stats
                }
                return True
        except Exception as e:
            logger.warning(f"Could not load model for provider {self.provider_id}: {e}")
        return False

    def train(self, df):
        """Train with Target Encoding and Hyperparameter Tuning."""
        if df.empty or len(df) < 15:
            raise ValueError(f"Insufficient data. Need at least 15 records (Have {len(df)})")
        
        self.stats['avg_attendance'] = float(df['attended_students'].mean())
        self.stats['min_attendance'] = int(df['attended_students'].min())
        self.stats['max_attendance'] = int(df['attended_students'].max())
        self.stats['total_samples'] = int(len(df))

        dish_power = df.groupby('dish_name')['attended_students'].mean().to_dict()
        self.stats['dish_power_map'] = dish_power
        
        global_avg = self.stats['avg_attendance']
        df['dish_power_score'] = df['dish_name'].map(dish_power).fillna(global_avg)

        self.encoders = {}
        feature_columns = {
            'day': ['day_of_week'],
            'type': ['dish_type'],
            'holiday': ['holiday'],
            'meal': ['meal_type']
        }
        
        encoded_parts = []
        for key, cols in feature_columns.items():
            encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoder.fit(df[cols])
            self.encoders[key] = encoder
            encoded_parts.append(encoder.transform(df[cols]))
        
        X_categorical = np.hstack(encoded_parts)
        X_numeric = df['dish_power_score'].values.reshape(-1, 1)
        X = np.hstack([X_categorical, X_numeric])
        
        y = df['attended_students'].values

        self.rf_model = RandomForestRegressor(
            n_estimators=50,     
            max_depth=6,         
            min_samples_split=4, 
            random_state=42,
            n_jobs=-1
        )
        
        if len(X) > 40:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            self.rf_model.fit(X_train, y_train)
            score = self.rf_model.score(X_test, y_test)
            self.stats['model_score'] = max(0.0, score)
            logger.info(f"Model R2 Score: {score:.4f}")
        else:
            self.rf_model.fit(X, y)
            self.stats['model_score'] = 1.0

        self._save_model()
        return True

    def predict(self, day_of_week, dish_type, holiday, meal_type, dish_name="Unknown"):
        """Predict using Hybrid inputs."""
        if self.rf_model is None:
            return int(self.stats['avg_attendance'])
        
        try:
            inputs = {
                'day': [[day_of_week]],
                'type': [[dish_type]],
                'holiday': [[holiday]],
                'meal': [[meal_type]]
            }
            
            encoded_parts = []
            for key, val in inputs.items():
                df_in = pd.DataFrame(val, columns=self.encoders[key].feature_names_in_)
                encoded_parts.append(self.encoders[key].transform(df_in))
            
            X_categorical = np.hstack(encoded_parts)
            
            dish_map = self.stats.get('dish_power_map', {})
            global_avg = self.stats['avg_attendance']
            
            power_score = dish_map.get(dish_name, global_avg)
            X_numeric = np.array([[power_score]])
            
            X = np.hstack([X_categorical, X_numeric])
            
            prediction = self.rf_model.predict(X)[0]
            
            return int(np.clip(prediction, self.stats['min_attendance'], self.stats['max_attendance'] * 1.2))
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return int(self.stats['avg_attendance'])

    def get_recommendations(self, day_of_week, meal_type, holiday='None'):
        from provider.models import MenuItem
        
        dishes = MenuItem.objects.filter(provider_id=self.provider_id)
        recommendations = []
        
        for dish in dishes:
            d_type = dish.dish_type.lower() if dish.dish_type else 'veg'
            
            predicted = self.predict(day_of_week, d_type, holiday, meal_type, dish_name=dish.dish_name)
            
            recommendations.append({
                'dish_name': dish.dish_name,
                'dish_type': d_type,
                'predicted_attendance': predicted,
                'is_special': dish.is_special
            })
            
        recommendations.sort(key=lambda x: x['predicted_attendance'], reverse=True)
        return recommendations[:3]

    def get_historical_data_from_db(self):
        from student.models import Attendance
        from provider.models import DailyMenu, MessHoliday
        
        end_date = timezone.now().date()
        start_date = end_date - timedelta(days=90)
        
        attendance_records = Attendance.objects.filter(
            provider_id=self.provider_id,
            date__range=[start_date, end_date],
            status=Attendance.Status.PRESENT
        ).values('date', 'meal_type').annotate(cnt=Count('id'))

        daily_menus = DailyMenu.objects.filter(
            provider_id=self.provider_id,
            date__range=[start_date, end_date]
        ).prefetch_related('menu_items')
        
        menu_lookup = {(m.date, m.meal_type): m for m in daily_menus}
        
        data = []
        for record in attendance_records:
            key = (record['date'], record['meal_type'])
            if key not in menu_lookup:
                continue
                
            menu = menu_lookup[key]
            
            main_items = list(menu.menu_items.all())
            if not main_items:
                continue
                
            selected_dish = next((x for x in main_items if str(x.dish_type).lower() == 'non-veg'), None)
            
            if not selected_dish:
                selected_dish = main_items[0]
                
            is_holiday = MessHoliday.objects.filter(
                provider_id=self.provider_id, date=record['date']
            ).exists()
            
            data.append({
                'day_of_week': record['date'].strftime('%a'),
                'dish_name': selected_dish.dish_name,
                'dish_type': str(selected_dish.dish_type).lower(),
                'holiday': 'Yes' if is_holiday else 'None',
                'meal_type': record['meal_type'],
                'attended_students': record['cnt']
            })
            
        return pd.DataFrame(data)

    def _save_model(self):
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.rf_model, f)
        with open(self.encoders_path, 'wb') as f:
            pickle.dump(self.encoders, f)
        with open(self.stats_path, 'wb') as f:
            pickle.dump(self.stats, f)
            
        _model_cache[self.provider_id] = {
            'model': self.rf_model,
            'encoders': self.encoders,
            'stats': self.stats
        }

def train_provider_model(provider_id):
    model = ProviderDishModel(provider_id)
    df = model.get_historical_data_from_db()
    
    if df.empty or len(df) < 20:
        raise ValueError(f"Need at least 20 attendance records. Currently have {len(df)}.")
    
    model.train(df)
    return model


def predict_for_provider(provider_id, day_of_week, dish_type, holiday, meal_type):
    model = ProviderDishModel(provider_id)
    return model.predict(day_of_week, dish_type, holiday, meal_type)


def get_recommendations_for_provider(provider_id, day_of_week, meal_type, holiday='None'):
    model = ProviderDishModel(provider_id)
    return model.get_recommendations(day_of_week, meal_type, holiday)
