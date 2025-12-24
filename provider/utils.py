from mess_app.ml.provider_model import predict_for_provider
from mess_app.models import PredictionLog
from student.models import Attendance
from django.utils import timezone


# def is_public_holiday(date):
#     """Simple holiday checker – expand later if needed."""
#     # Add your custom holiday rules
#     # You can integrate with Indian calendar later
#     INDIAN_FIXED_HOLIDAYS = {
#         (1, 26),    # Republic Day
#         (8, 15),    # Independence Day
#         (10, 2),    # Gandhi Jayanti
#     }
#     return (date.month, date.day) in INDIAN_FIXED_HOLIDAYS
from provider.holiday_service import is_indian_public_holiday

def is_public_holiday(date):
    return is_indian_public_holiday(date)



def create_prediction_log(provider, meal_type, menu_items):
    today = timezone.now().date()

    # Check if log already exists (avoid duplicates)
    if PredictionLog.objects.filter(
        provider=provider,
        date=today,
        meal_type=meal_type
    ).exists():
        return  # prevent duplicate logs

    # Pick main dish (can be improved later)
    main_dish = menu_items.first()
    if not main_dish:
        return

    dish_name = main_dish.dish_name
    dish_type = main_dish.dish_type.lower()

    day = today.strftime("%a")  # Mon, Tue, Wed...
    holiday = "Yes" if is_public_holiday(today) else "None"

    predicted = predict_for_provider(
        provider_id=provider.id,
        day_of_week=day,
        dish_type=dish_type,
        holiday=holiday,
        meal_type=meal_type
    )

    PredictionLog.objects.create(
        provider=provider,
        date=today,
        meal_type=meal_type,
        dish_name=dish_name,
        dish_type=dish_type,
        predicted_attendance=predicted,
    )
