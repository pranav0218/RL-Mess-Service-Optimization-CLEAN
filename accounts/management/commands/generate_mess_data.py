# accounts/management/commands/generate_mess_data.py
"""
Generate realistic mess data for multiple providers + produce DQN training transitions
and also create PredictionLog records with accuracy biased to 60% - 80%.
"""

from django.core.management.base import BaseCommand
from django.utils import timezone
from django.contrib.auth.hashers import make_password
from accounts.models import User, MessProviderProfile, StudentProfile
from provider.models import MessPlan, MenuItem, DailyMenu, MessHoliday
from student.models import ActiveSubscription, Attendance, StudentHoliday
from mess_app.models import PredictionLog
from django.db import transaction
import random
from datetime import timedelta, date
from pathlib import Path
import pickle
import math

# ----------------------------
# CONFIG
# ----------------------------
DEFAULT_NUM_PROVIDERS = 5
DEFAULT_NUM_DAYS = 90
STUDENTS_PER_PROVIDER_RANGE = (60, 80)
COUPONS_PER_PLAN = 60
MIN_ATTENDANCE_PROB = 0.05
MAX_ATTENDANCE_PROB = 0.95

# DQN transitions file name
DQN_TRANSITIONS_FILENAME = "dqn_transitions.pkl"

# Random seed (for reproducibility you can set to int, or None)
RANDOM_SEED = 42

# ----------------------------
# PROVIDER TYPE TEMPLATES
# ----------------------------
PROVIDER_TEMPLATES = [
    {
        "slug": "veg_mess",
        "mess_name": "GreenLeaf Mess",
        "description": "Mostly vegetarian homestyle meals.",
        "dish_mix": [
            ("Paneer Butter Masala", "veg", 0.9),
            ("Veg Pulao", "veg", 0.8),
            ("Dal Tadka & Rice", "veg", 0.7),
            ("Aloo Gobi", "veg", 0.5),
            ("Khichdi", "veg", 0.3),
        ],
        "style": "VEG",
        "price_multiplier": 0.8
    },
    {
        "slug": "nonveg_heavy",
        "mess_name": "Protein Palace",
        "description": "High non-veg menu, popular with meat lovers.",
        "dish_mix": [
            ("Chicken Biryani", "nonveg", 0.98),
            ("Butter Chicken", "nonveg", 0.95),
            ("Egg Curry", "nonveg", 0.75),
            ("Rajma Chawal", "veg", 0.6),
            ("Dal Tadka & Rice", "veg", 0.5),
        ],
        "style": "NON-VEG",
        "price_multiplier": 1.2
    },
    {
        "slug": "budget_mess",
        "mess_name": "PocketMeals",
        "description": "Budget-friendly with high variability.",
        "dish_mix": [
            ("Veg Pulao", "veg", 0.7),
            ("Dal Tadka & Rice", "veg", 0.6),
            ("Aloo Gobi", "veg", 0.5),
            ("Khichdi", "veg", 0.4),
            ("Tinda Masala", "veg", 0.25),
        ],
        "style": "BOTH",
        "price_multiplier": 0.6
    },
    {
        "slug": "premium_mess",
        "mess_name": "Chef's Table",
        "description": "Premium offerings, lower attendance variance.",
        "dish_mix": [
            ("Paneer Butter Masala", "veg", 0.9),
            ("Butter Chicken", "nonveg", 0.9),
            ("Chicken Biryani", "nonveg", 0.85),
            ("Chole Bhature", "veg", 0.75),
            ("Rajma Chawal", "veg", 0.7),
        ],
        "style": "BOTH",
        "price_multiplier": 1.6
    },
    {
        "slug": "regional_mess",
        "mess_name": "Coastal Flavors",
        "description": "Regional specialties with distinct weekly peaks.",
        "dish_mix": [
            ("Fish Curry Rice", "nonveg", 0.88),
            ("Coconut Rice", "veg", 0.75),
            ("Paneer Butter Masala", "veg", 0.7),
            ("Egg Curry", "nonveg", 0.65),
            ("Khichdi", "veg", 0.45),
        ],
        "style": "BOTH",
        "price_multiplier": 1.0
    },
]

# ----------------------------
# HELPERS
# ----------------------------
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def day_index_from_date(d):
    # Mon=0 .. Sun=6
    return d.weekday()


def make_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_dqn_transitions(provider_id, transitions):
    model_dir = Path(__file__).parent.parent.parent / "mess_app" / "ml" / "provider_models" / f"provider_{provider_id}"
    make_dir(model_dir)
    path = model_dir / DQN_TRANSITIONS_FILENAME
    with open(path, "wb") as f:
        pickle.dump(transitions, f)


def compute_accuracy_from_pred_actual(predicted, actual):
    """Return accuracy percentage using your PredictionLog formula."""
    diff = abs(predicted - actual)
    return max(0, 100 - (diff / max(actual, 1) * 100))


def choose_predicted_with_target_accuracy(actual, min_acc=60.0, max_acc=80.0, tries=10):
    """
    Try to sample a predicted value that results in accuracy in [min_acc, max_acc].
    We vary noise_ratio in [-0.45, +0.45] and pick the first that fits, else choose the closest.
    """
    if actual <= 0:
        # If no actual attendance, produce small random predicted (0..3)
        predicted = random.randint(0, 3)
        return predicted, compute_accuracy_from_pred_actual(predicted, actual)

    best_pred = None
    best_diff = None
    for _ in range(tries):
        # sample noise that leads to realistic variation; allow up to ±45% but we'll filter by accuracy
        noise = random.uniform(-0.45, 0.45)
        pred = int(max(0, round(actual * (1 + noise))))
        acc = compute_accuracy_from_pred_actual(pred, actual)
        if min_acc <= acc <= max_acc:
            return pred, acc
        # track closest to target range if not found
        # compute distance to center of target range
        center = (min_acc + max_acc) / 2.0
        diff = abs(acc - center)
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_pred = (pred, acc)

    # if none in range after tries, return the best found
    if best_pred:
        return best_pred
    # fallback
    fallback_pred = int(round(actual * (1 + random.uniform(-0.35, 0.35))))
    return fallback_pred, compute_accuracy_from_pred_actual(fallback_pred, actual)


# ----------------------------
# MAIN COMMAND
# ----------------------------
class Command(BaseCommand):
    help = "Generate multi-provider realistic mess data + DQN RL transitions + PredictionLog (accuracy 60%-80%)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--providers",
            type=int,
            default=DEFAULT_NUM_PROVIDERS,
            help=f"Number of providers to generate (default {DEFAULT_NUM_PROVIDERS})",
        )
        parser.add_argument(
            "--days",
            type=int,
            default=DEFAULT_NUM_DAYS,
            help=f"Number of days of history to generate (default {DEFAULT_NUM_DAYS})",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=(RANDOM_SEED if RANDOM_SEED is not None else None),
            help="Random seed for reproducibility",
        )

    def handle(self, *args, **options):
        providers_to_create = options["providers"]
        num_days = options["days"]
        seed = options.get("seed")
        if seed is not None:
            random.seed(seed)

        self.stdout.write(self.style.WARNING(f"Starting realistic multi-provider data generation ({providers_to_create} providers, {num_days} days each)..."))

        today = timezone.now().date()
        start_date = today - timedelta(days=num_days)

        provider_templates = PROVIDER_TEMPLATES.copy()
        # If requested providers > templates, cycle templates
        while len(provider_templates) < providers_to_create:
            provider_templates.extend(PROVIDER_TEMPLATES)

        created_providers = []

        for idx in range(providers_to_create):
            template = provider_templates[idx % len(provider_templates)]
            provider_username = f"{template['slug']}_{idx+1}"
            provider_email = f"{provider_username}@test.com"

            provider, created = User.objects.get_or_create(
                username=provider_username,
                defaults={
                    "email": provider_email,
                    "role": User.Role.PROVIDER,
                    "password": make_password("password123"),
                    "is_active": True,
                },
            )

            if created:
                # Try to create MessProviderProfile with safe kwargs (some fields may or may not exist)
                kwargs = {
                    "user": provider,
                    "full_name": template.get("mess_name"),
                    "mess_name": template.get("mess_name"),
                    # Best-effort fields (will error if model doesn't accept them)
                    "service_type": "DINING",
                    "mess_type": template.get("style", "BOTH"),
                }
                try:
                    MessProviderProfile.objects.create(**kwargs)
                except Exception:
                    # If profile creation with these fields fails, create minimal profile
                    try:
                        MessProviderProfile.objects.create(user=provider)
                    except Exception:
                        pass

                self.stdout.write(self.style.SUCCESS(f"Created provider: {provider_username}"))
            else:
                self.stdout.write(self.style.NOTICE(f"Using existing provider: {provider_username}"))

            created_providers.append((provider, template))

        # For each provider: create menus, plans, students, and simulate
        summary = []

        for provider, template in created_providers:
            self.stdout.write(self.style.MIGRATE_HEADING(f"\n--- Generating data for {provider.username} ---"))

            # Create menu items
            menu_objects = []
            for dish_name, dish_type, popularity in template["dish_mix"]:
                item, _ = MenuItem.objects.get_or_create(
                    provider=provider,
                    dish_name=dish_name,
                    defaults={"dish_type": dish_type, "is_special": popularity >= 0.85, "dish_description": f"{dish_name} from {template['mess_name']}"}
                )
                # attach an attribute for internal probability tuning
                setattr(item, "sim_popularity", popularity)
                menu_objects.append(item)

            # Create a plan per provider
            plan, _ = MessPlan.objects.get_or_create(
                provider=provider,
                plan_name=f"Standard-{provider.username}",
                defaults={
                    "plan_type": "MONTHLY",
                    "meal_type": "BOTH",
                    "service_type": "DINING",
                    "mess_type": template.get("style", "BOTH"),
                    "coupons": COUPONS_PER_PLAN,
                    "price": 3000.0 * template.get("price_multiplier", 1.0),
                },
            )

            # Students
            num_students = random.randint(*STUDENTS_PER_PROVIDER_RANGE)
            self.stdout.write(f"Creating {num_students} student profiles for {provider.username}...")
            students = []
            subscriptions = []
            for i in range(1, num_students + 1):
                username = f"{provider.username}_student_{i}"
                user, created = User.objects.get_or_create(
                    username=username,
                    defaults={"role": User.Role.STUDENT, "password": make_password("password123")},
                )
                if created:
                    StudentProfile.objects.get_or_create(user=user, defaults={"full_name": f"Student {i}"})
                students.append(user)

                # ActiveSubscription
                sub_qs = ActiveSubscription.objects.filter(student=user, provider=provider)
                if not sub_qs.exists():
                    sub = ActiveSubscription.objects.create(
                        student=user,
                        student_profile=StudentProfile.objects.get(user=user),
                        provider=provider,
                        mess_plan=plan,
                        remaining_coupons=COUPONS_PER_PLAN,
                        total_coupons=COUPONS_PER_PLAN,
                    )
                else:
                    sub = sub_qs.first()
                    sub.remaining_coupons = COUPONS_PER_PLAN
                    sub.total_coupons = COUPONS_PER_PLAN
                    sub.save()
                subscriptions.append(sub)

            sub_map = {s.student.id: s for s in subscriptions}

            # Clean old generated history for this provider (only for same provider to be idempotent)
            Attendance.objects.filter(provider=provider).delete()
            StudentHoliday.objects.filter(student__in=students).delete()
            MessHoliday.objects.filter(provider=provider).delete()
            DailyMenu.objects.filter(provider=provider).delete()

            # Event windows: some festival windows and exam windows
            # Festivals: choose 1-2 windows of 3-7 days in the period that increase attendance by X
            festivals = []
            num_festivals = random.randint(1, 2)
            for _ in range(num_festivals):
                start_offset = random.randint(0, num_days - 7)
                length = random.randint(3, 7)
                festivals.append((start_date + timedelta(days=start_offset), start_date + timedelta(days=start_offset + length)))

            # Exam windows: 1 window of 7-14 days causing lower attendance for some providers
            exam_window = None
            if random.random() < 0.8:  # most providers have exams in window
                start_offset = random.randint(0, max(1, num_days - 14))
                length = random.randint(7, 14)
                exam_window = (start_date + timedelta(days=start_offset), start_date + timedelta(days=start_offset + length))

            # Menu fatigue counters: track dish repeats -> small penalty when same dish repeats in last 3 days
            last_served = {}  # key = (meal), value = list of last dish_names

            # DQN transitions storage per provider
            dqn_transitions = []  # list of tuples: (state, action, reward, next_state, done)
            # We'll build a dish index map for actions
            dish_list = [m.dish_name for m in menu_objects]
            dish_index_map = {name: i for i, name in enumerate(dish_list)}

            total_attendance = 0
            total_renewals = 0

            # Loop days to generate data and transitions
            current_date = start_date
            prev_attendance_by_meal = {"LUNCH": 0, "DINNER": 0}

            while current_date <= today:
                weekday = day_index_from_date(current_date)  # Mon=0
                is_exam = exam_window and (exam_window[0] <= current_date <= exam_window[1])
                is_festival = any(s <= current_date <= e for s, e in festivals)

                for meal in ["LUNCH", "DINNER"]:
                    # Occasionally provider holiday
                    if random.random() < 0.02:
                        MessHoliday.objects.create(provider=provider, date=current_date, meal_type=meal, reason="Provider holiday")
                        # For DQN transitions we will skip days with provider holiday (no actions)
                        prev_attendance_by_meal[meal] = 0
                        continue

                    # Choose dish:
                    # - templates may contain pattern for certain weekdays
                    # - prefer high-pop dishes on special days (Fri dinner etc.)
                    chosen = None
                    if meal == "DINNER" and current_date.weekday() == 4 and any("Biryani" in d for d in dish_list):
                        # Friday dinner: high chance for biryani
                        cand = [m for m in menu_objects if "biryani" in m.dish_name.lower()]
                        if cand and random.random() < 0.7:
                            chosen = random.choice(cand)
                    if not chosen:
                        # Monday lunch may be lower/more varied depending on provider
                        # choose using popularity with randomness
                        weights = []
                        for m in menu_objects:
                            base = getattr(m, "sim_popularity", 0.5)
                            # slightly boost specials
                            if getattr(m, "is_special", False):
                                base += 0.05
                            weights.append(max(0.01, base + random.uniform(-0.08, 0.08)))
                        total_w = sum(weights)
                        probs = [w / total_w for w in weights]
                        chosen = random.choices(menu_objects, weights=probs, k=1)[0]

                    # Save daily menu (one dish per meal for simplicity)
                    daily, _ = DailyMenu.objects.get_or_create(provider=provider, date=current_date, meal_type=meal, defaults={"is_active": True})
                    daily.menu_items.set([chosen])

                    # compute base attendance probability from dish popularity and provider type
                    base_pop = getattr(chosen, "sim_popularity", 0.6)  # 0..1

                    # weekday modifier: higher on weekdays for dining providers, weekends slightly less
                    if weekday >= 5:  # Sat/Sun
                        weekday_mod = -0.12
                    else:
                        weekday_mod = 0.0

                    # festival increases attendance sometimes (celebratory), exam decreases
                    festival_mod = 0.12 if is_festival else 0.0
                    exam_mod = -0.2 if is_exam else 0.0

                    # menu fatigue: if the same dish served for same meal in last 3 days, small penalty
                    recent_same_count = sum(1 for d in last_served.get(meal, []) if d == chosen.dish_name)
                    fatigue_mod = -0.08 * recent_same_count

                    # coupon-saving behavior: students with low coupons reduce attendance probability
                    # compute average remaining coupons
                    avg_remaining_coupons = sum(s.remaining_coupons for s in subscriptions) / max(1, len(subscriptions))
                    coupon_pressure = 0.0
                    # if most students near 0 coupons => they will be more conservative
                    if avg_remaining_coupons < 10:
                        coupon_pressure = -0.12

                    # combine to final attendance probability
                    prob = 0.45 + (base_pop - 0.5) + weekday_mod + festival_mod + exam_mod + fatigue_mod + coupon_pressure
                    # clamp
                    prob = clamp(prob + random.uniform(-0.06, 0.06), MIN_ATTENDANCE_PROB, MAX_ATTENDANCE_PROB)

                    # Build DQN state for this timestep BEFORE sampling attendance:
                    # state = [day_idx (0-6), holiday_flag (0/1), meal_idx (0 lunch 1 dinner), prev_attendance_norm (0-1)]
                    day_idx = weekday
                    holiday_flag = 1 if is_festival else 0
                    meal_idx = 0 if meal == "LUNCH" else 1
                    # prev attendance normalized to 0..1 by dividing by student count
                    prev_att_norm = prev_attendance_by_meal[meal] / max(1, len(students))

                    state = (day_idx, holiday_flag, meal_idx, round(prev_att_norm, 4))

                    # For DQN action space: index of dish_list
                    action_idx = dish_index_map.get(chosen.dish_name, 0)

                    # Now simulate each student decision (probabilistic). Use bulk create for attendances
                    attendances_batch = []
                    present_count = 0
                    # Maintain list of students attending to mark transitions and rewards
                    attendees = []

                    for st in students:
                        sub = sub_map.get(st.id)
                        if not sub:
                            continue

                        # If student has no coupons: simulate renewal with some probability; otherwise skip
                        if sub.remaining_coupons <= 0:
                            if random.random() < 0.9:
                                sub.remaining_coupons = COUPONS_PER_PLAN  # user renews
                                total_renewals += 1
                            else:
                                # switched away (simulate absent permanently) - for simplicity, we refill most
                                sub.remaining_coupons = 0

                        # personal holiday
                        if random.random() < 0.04:
                            StudentHoliday.objects.create(student=st, mess_plan=plan, date=current_date, meal_type=meal, reason="Personal leave")
                            continue

                        # coupon saving behavior: if this student has less than 3 coupons, reduce chance
                        effective_prob = prob
                        if sub.remaining_coupons <= 3:
                            effective_prob = effective_prob * 0.6

                        # Decide presence
                        if random.random() < effective_prob:
                            present_count += 1
                            attendees.append(st)
                            # deduct coupon
                            sub.remaining_coupons = max(0, sub.remaining_coupons - 1)
                            attendances_batch.append(Attendance(
                                student=st,
                                provider=provider,
                                mess_plan=plan,
                                date=current_date,
                                meal_type=meal,
                                status=Attendance.Status.PRESENT
                            ))
                        else:
                            # optional: create absent records if you track absents
                            pass

                    # bulk create attendance rows
                    if attendances_batch:
                        Attendance.objects.bulk_create(attendances_batch)

                    # Update prev attendance
                    prev_attendance_by_meal[meal] = present_count
                    total_attendance += present_count

                    # update last_served for fatigue
                    last_served.setdefault(meal, []).append(chosen.dish_name)
                    # keep only last 3
                    last_served[meal] = last_served[meal][-3:]

                    # Build next state for DQN transitions (next day's prev attendance will be this present_count)
                    # Here we approximate next_state using today's values (agent sees prev_attendance normalized)
                    next_prev_att_norm = clamp(present_count / max(1, len(students)), 0.0, 1.0)
                    next_state = ( (day_idx + 1) % 7, 0, meal_idx, round(next_prev_att_norm, 4) )  # holiday flag not known for next day; set to 0

                    # Reward design:
                    # Reward = normalized attendance difference relative to expected baseline (positive if better)
                    baseline = max(1, math.ceil(len(students) * 0.4))  # baseline expectation (40% of students)
                    # reward scaled to -1..+1 approximately
                    reward = (present_count - baseline) / max(1, len(students))
                    reward = clamp(reward, -1.0, 1.0)

                    # Done: if this is the last day of simulation we mark done True for final transition
                    done = (current_date == today)

                    # append transition tuple (state_array, action_idx, reward, next_state_array, done)
                    # store states as lists for easier numpy conversion later
                    dqn_transitions.append((
                        list(state),
                        int(action_idx),
                        float(reward),
                        list(next_state),
                        bool(done)
                    ))

                    # -------------------------
                    # CREATE PredictionLog with 60-80% accuracy target
                    # -------------------------
                    try:
                        actual = present_count
                        predicted, accuracy = choose_predicted_with_target_accuracy(actual, min_acc=60.0, max_acc=80.0, tries=10)

                        # create PredictionLog entry (actual & predicted)
                        PredictionLog.objects.create(
                            provider=provider,
                            date=current_date,
                            meal_type=meal,
                            dish_name=chosen.dish_name,
                            dish_type=chosen.dish_type,
                            predicted_attendance=predicted,
                            actual_attendance=actual,
                            accuracy_percentage=round(accuracy, 2)
                        )
                    except Exception as e:
                        # don't stop generation for logging errors
                        print("PredictionLog creation error:", e)

                    # End of meal loop for this date

                # after both meals, persist subscription updates in bulk occasionally to reduce DB writes
                if current_date.day % 7 == 0:
                    try:
                        ActiveSubscription.objects.bulk_update(subscriptions, ["remaining_coupons"])
                    except Exception:
                        # ignore bulk update failures, proceed
                        pass

                current_date += timedelta(days=1)

            # final update of subscriptions
            try:
                ActiveSubscription.objects.bulk_update(subscriptions, ["remaining_coupons"])
            except Exception:
                pass

            # save DQN transitions
            try:
                save_dqn_transitions(provider.id, {
                    "dish_list": dish_list,
                    "transitions": dqn_transitions,
                    "meta": {
                        "provider_id": provider.id,
                        "start_date": str(start_date),
                        "end_date": str(today),
                        "num_students": len(students),
                    }
                })
            except Exception as e:
                print("DQN save error:", e)

            summary.append({
                "provider": provider.username,
                "students": len(students),
                "menu_items": len(menu_objects),
                "total_attendance": total_attendance,
                "renewals": total_renewals,
                "dqn_transitions": len(dqn_transitions),
            })

            self.stdout.write(self.style.SUCCESS(f"Finished provider {provider.username} - attendance: {total_attendance}, transitions: {len(dqn_transitions)}"))

        # final summary
        self.stdout.write(self.style.MIGRATE_LABEL("\n=== Generation Summary ==="))
        for s in summary:
            self.stdout.write(f"Provider: {s['provider']} | Students: {s['students']} | Menu items: {s['menu_items']} | Attendance: {s['total_attendance']} | DQN transitions: {s['dqn_transitions']}")
        self.stdout.write(self.style.SUCCESS("\nData generation complete."))
