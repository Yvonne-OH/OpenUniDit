"""Shared dimensions and validation for offline replay audits."""
DIMS=((1280,720),(1024,1024),(1920,1088),(2048,2048))
def check(value,why):
    if not value:raise ValueError(why)
