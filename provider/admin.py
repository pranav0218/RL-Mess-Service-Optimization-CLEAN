from django.contrib import admin
from .models import MessPlan

def get_all_fields(model):
    return [field.name for field in model._meta.get_fields() if not field.many_to_many and not field.one_to_many]


@admin.register(MessPlan)
class MessPlanAdmin(admin.ModelAdmin):
    list_display = get_all_fields(MessPlan) 
    search_fields = ("plan_name", "provider__username", "description") 
    list_filter = ("plan_type", "meal_type", "service_type", "mess_type", "created_at")
    raw_id_fields = ("provider",)
    readonly_fields = ("created_at", "updated_at") 
