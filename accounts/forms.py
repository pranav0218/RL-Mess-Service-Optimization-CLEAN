from django import forms
from django.contrib.auth.forms import UserCreationForm
from .models import User, Student, Provider
from provider.models import *
from .models import SubscriptionRequest, User
from provider.models import MessPlan


class SubscriptionRequestForm(forms.ModelForm):
    class Meta:
        model = SubscriptionRequest
        fields = "__all__"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.fields["student"].queryset = User.objects.filter(role=User.Role.STUDENT)

        self.fields["provider"].queryset = User.objects.filter(role=User.Role.PROVIDER)

        if "provider" in self.data: 
            try:
                provider_id = int(self.data.get("provider"))
                self.fields["plan"].queryset = MessPlan.objects.filter(provider_id=provider_id)
            except (ValueError, TypeError):
                self.fields["plan"].queryset = MessPlan.objects.none()
        elif self.instance.pk: 
            self.fields["plan"].queryset = MessPlan.objects.filter(provider=self.instance.provider)
        else:
            self.fields["plan"].queryset = MessPlan.objects.none()