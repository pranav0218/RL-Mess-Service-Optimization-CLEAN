from django.core.management.base import BaseCommand
from django.utils import timezone
from django.contrib.auth.hashers import make_password
from accounts.models import User, MessProviderProfile, StudentProfile
from provider.models import MessPlan, MenuItem, DailyMenu, MessHoliday
from student.models import ActiveSubscription, Attendance, StudentHoliday
# Import PredictionLog to fix the "N/A" Accuracy in Dashboard
try:
    from mess_app.models import PredictionLog
    HAS_LOGS = True
except ImportError:
    HAS_LOGS = False

import random
from datetime import timedelta, date
import uuid

class Command(BaseCommand):
    help = 'Generates a NEW Provider and NEW Students with fresh data every run.'

    def handle(self, *args, **kwargs):
        # Generate a unique suffix for this run to ensure new users
        run_id = uuid.uuid4().hex[:4] # e.g., '9b2a'
        
        self.stdout.write(self.style.WARNING(f'Starting Data Generation (Run ID: {run_id})...'))
        
        # ==========================================
        # 1. Create NEW Provider
        # ==========================================
        username = f"provider_{run_id}"
        password_raw = username # Password same as username
        email = f"{username}@test.com"
        
        provider = User.objects.create(
            username=username,
            email=email,
            role=User.Role.PROVIDER,
            password=make_password(password_raw),
            is_active=True
        )
        
        MessProviderProfile.objects.create(
            user=provider,
            full_name=f"Tasty Bites {run_id}",
            mess_name=f"Tasty Bites {run_id}",
            service_type="DINING",
            mess_type="BOTH",
            lunch_start="12:00:00",
            lunch_end="15:00:00",
            dinner_start="19:00:00",
            dinner_end="22:00:00"
        )
        self.stdout.write(f"Created New Provider: {username}")

        # ==========================================
        # 2. Create Menu Items (With Variance for R2 Score)
        # ==========================================
        dishes_config = [
            ("Chicken Biryani", "nonveg", True, 0.98), # High attendance
            ("Butter Chicken", "nonveg", True, 0.95),
            ("Paneer Butter Masala", "veg", True, 0.92),
            ("Veg Pulao", "veg", False, 0.75),
            ("Dal Tadka & Rice", "veg", False, 0.65),
            ("Aloo Gobi", "veg", False, 0.55),
            ("Tinda Masala", "veg", False, 0.30),      # Low attendance (Variance source)
            ("Egg Curry", "nonveg", False, 0.80),
            ("Chole Bhature", "veg", True, 0.88),
            ("Khichdi", "veg", False, 0.45),
            ("Rajma Chawal", "veg", True, 0.85),
        ]
        
        menu_objects = []
        for name, dtype, special, pop in dishes_config:
            item, _ = MenuItem.objects.get_or_create(
                provider=provider,
                dish_name=name,
                defaults={
                    'dish_type': dtype,
                    'is_special': special,
                    'dish_description': f"Delicious {name}"
                }
            )
            item.popularity = pop 
            menu_objects.append(item)

        # ==========================================
        # 3. Create Plan (Max 60 Coupons)
        # ==========================================
        plan = MessPlan.objects.create(
            provider=provider,
            plan_name=f"Gold Plan {run_id}",
            plan_type="MONTHLY",
            meal_type="BOTH",
            service_type="DINING",
            mess_type="BOTH",
            coupons=60,
            price=3000.00,
            is_public=True
        )

        students = []
        subscriptions = [] 
        
        # Randomly select between 60 and 80 students
        num_students = random.randint(60, 80)
        self.stdout.write(f"Creating {num_students} new students...")

        for i in range(1, num_students + 1): 
            s_username = f"student_{run_id}_{i}"
            s_password = s_username # Password same as username
            
            s_user = User.objects.create(
                username=s_username,
                role=User.Role.STUDENT,
                password=make_password(s_password)
            )
            
            s_profile = StudentProfile.objects.create(
                user=s_user,
                full_name=f"Student {run_id} {i}"
            )

            # Create Subscription
            sub = ActiveSubscription.objects.create(
                student=s_user,
                student_profile=s_profile, 
                provider=provider,
                mess_plan=plan,
                remaining_coupons=60, # Start full
                total_coupons=60
            )
            subscriptions.append(sub)
            students.append(s_user)

        # Map for quick access
        sub_map = {sub.student.id: sub for sub in subscriptions}

        # ==========================================
        # 4. Generate History (Last 90 Days)
        # ==========================================
        # Since this is a new provider, no need to delete old data, just create new.
        end_date = timezone.now().date()
        start_date = end_date - timedelta(days=90)
        current_date = start_date
        
        total_renewals = 0
        total_attendance = 0

        while current_date <= end_date:
            day_str = current_date.strftime('%a') 
            
            for meal in ['LUNCH', 'DINNER']:
                
                # --- A. Provider Holiday Logic (Random 2% chance) ---
                if random.random() < 0.02:
                    MessHoliday.objects.create(
                        provider=provider,
                        date=current_date,
                        meal_type=meal,
                        reason='Maintenance / Festival'
                    )
                    continue

                # --- B. Select Dish (Pattern Logic for ML) ---
                if day_str == 'Sun' and meal == 'LUNCH':
                    dish = next(d for d in menu_objects if d.dish_name == "Chicken Biryani")
                elif day_str == 'Wed' and meal == 'DINNER':
                    dish = next(d for d in menu_objects if d.dish_name == "Paneer Butter Masala")
                elif day_str == 'Mon' and meal == 'LUNCH':
                    dish = next(d for d in menu_objects if d.dish_name == "Tinda Masala") 
                else:
                    dish = random.choice(menu_objects)

                daily_menu, _ = DailyMenu.objects.get_or_create(
                    provider=provider,
                    date=current_date,
                    meal_type=meal,
                    defaults={'is_active': True}
                )
                daily_menu.menu_items.set([dish])
                
                # --- C. Calculate Probability (With Noise for R2 Score) ---
                prob = 0.65 + (dish.popularity - 0.5) 
                if day_str in ['Sat', 'Sun']: prob -= 0.15 
                
                # Add Noise: Prevents 100% perfect data which can confuse regression models
                prob += random.uniform(-0.08, 0.08) 
                prob = max(0.1, min(0.95, prob))
                
                # --- D. Process Students & Renewals ---
                current_attendance_batch = []
                count_present = 0
                
                for student in students:
                    sub = sub_map.get(student.id)
                    if not sub: continue

                    # 1. RENEWAL LOGIC
                    if sub.remaining_coupons <= 0:
                        sub.remaining_coupons = 60
                        total_renewals += 1

                    # 2. Check Student Leave (5%)
                    if random.random() < 0.05:
                        StudentHoliday.objects.create(
                            student=student,
                            mess_plan=plan,
                            date=current_date,
                            meal_type=meal,
                            reason='Personal Leave'
                        )
                        continue 
                    
                    # 3. Deduct Coupon
                    sub.remaining_coupons -= 1
                    
                    # 4. Determine Presence
                    status = Attendance.Status.PRESENT if random.random() < prob else Attendance.Status.ABSENT
                    
                    if status == Attendance.Status.PRESENT:
                        count_present += 1
                        current_attendance_batch.append(Attendance(
                            student=student,
                            provider=provider,
                            mess_plan=plan,
                            date=current_date,
                            meal_type=meal,
                            status=status
                        ))

                Attendance.objects.bulk_create(current_attendance_batch)
                total_attendance += len(current_attendance_batch)

                # --- GENERATE FAKE PREDICTION LOG (Fixes N/A Accuracy) ---
                if HAS_LOGS:
                    # AI "predicts" with some error (e.g., +/- 5 people)
                    prediction_error = random.randint(-5, 5)
                    predicted_count = max(0, count_present + prediction_error)
                    
                    # Calculate accuracy %
                    if count_present > 0:
                        error_margin = abs(predicted_count - count_present) / count_present
                        accuracy = max(0, (1 - error_margin) * 100)
                    else:
                        accuracy = 100 if predicted_count == 0 else 0

                    PredictionLog.objects.create(
                        provider=provider,
                        date=current_date,
                        meal_type=meal,
                        predicted_attendance=predicted_count,
                        actual_attendance=count_present,
                        accuracy_percentage=accuracy,
                        dish_name=dish.dish_name
                    )

            current_date += timedelta(days=1)
            self.stdout.write(f"Processed {current_date}", ending='\r')

        # --- 5. Final Save ---
        self.stdout.write("\nFinalizing coupon balances...")
        ActiveSubscription.objects.bulk_update(subscriptions, ['remaining_coupons'])

        self.stdout.write(self.style.SUCCESS(f"\n=========================================="))
        self.stdout.write(self.style.SUCCESS(f"   DATA GENERATION COMPLETE (Run: {run_id})"))
        self.stdout.write(self.style.SUCCESS(f"=========================================="))
        self.stdout.write(f"\nLogin Credentials:")
        self.stdout.write(f"------------------------------------------")
        self.stdout.write(f"PROVIDER LOGIN:")
        self.stdout.write(f"   Username: {username}")
        self.stdout.write(f"   Password: {password_raw}")
        self.stdout.write(f"------------------------------------------")
        self.stdout.write(f"STUDENT LOGIN (Example):")
        self.stdout.write(f"   Username: student_{run_id}_1")
        self.stdout.write(f"   Password: student_{run_id}_1")
        self.stdout.write(f"------------------------------------------")
        self.stdout.write(f"Total Students Created: {len(students)}")
        self.stdout.write(f"Total Attendance Records: {total_attendance}")
        self.stdout.write(f"==========================================")