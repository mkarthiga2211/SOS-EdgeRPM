from opacus.accountants import RDPAccountant
 
class DPAccountantWrapper:
    """Wrapper for Opacus RDP accountant."""
    def __init__(self):
        self.accountant = RDPAccountant()
 
    def get_epsilon(self, delta):
        pass
