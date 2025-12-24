import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from .provider_model import ProviderDishModel
from .dqn_model import DQNProviderAgent
from provider.models import MenuItem

def train_dqn_for_provider(provider_id):
    data_provider = ProviderDishModel(provider_id)
    df = data_provider.get_historical_data_from_db()
    
    if df.empty:
        return None

    menu_items = list(MenuItem.objects.filter(provider_id=provider_id).values_list('dish_name', flat=True))
    dish_to_index = {name: i for i, name in enumerate(menu_items)}
    action_dim = len(menu_items)

    if action_dim == 0:
        return None

    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    state_features = df[['day_of_week', 'holiday', 'meal_type']]
    encoder.fit(state_features)
    
    X_encoded = encoder.transform(state_features)
    state_dim = X_encoded.shape[1]

    agent = DQNProviderAgent(provider_id, state_dim, action_dim)

    episodes = 50 
    
    for e in range(episodes):
        for index, row in df.iterrows():
            state = X_encoded[index]
            
            dish_name = row['dish_name']
            if dish_name not in dish_to_index:
                continue 
            action = dish_to_index[dish_name]
            
            reward = row['attended_students'] / 100.0 
            
            if index + 1 < len(df):
                next_state = X_encoded[index + 1]
                done = False
            else:
                next_state = np.zeros(state_dim)
                done = True

            agent.remember(state, action, reward, next_state, done)
            
            agent.replay()
        
        agent.update_target()

    agent.save_model()
    
    import pickle
    with open(agent.model_dir / 'dqn_meta.pkl', 'wb') as f:
        pickle.dump({'encoder': encoder, 'dish_map': menu_items}, f)
        
    return agent