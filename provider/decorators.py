from django.contrib import messages
from django.shortcuts import redirect

def provider_required(function):
    """
    A decorator that checks if the logged-in user has the 'PROVIDER' role.
    Redirects to the home page with an error message if they don't.
    """
    def wrap(request, *args, **kwargs):
        if request.user.role == 'PROVIDER':
            return function(request, *args, **kwargs)
        else:
            messages.error(request, "Access Denied: This page is for providers only.")
            return redirect('home') 
    
    return wrap