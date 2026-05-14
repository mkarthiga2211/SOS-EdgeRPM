class EnergyMeter:
    """Per-inference mJ estimator based on hardware profile."""
    def __init__(self, device_profile="jetson_nano"):
        self.device_profile = device_profile
 
    def estimate(self, model, input_shape):
        """Estimates energy consumption in mJ."""
        pass
