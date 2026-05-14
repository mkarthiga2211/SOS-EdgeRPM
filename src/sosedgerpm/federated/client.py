import flwr as fl
 
class EdgeClient(fl.client.NumPyClient):
    """Flower client for edge nodes."""
    def __init__(self, model, trainloader, valloader):
        self.model = model
        self.trainloader = trainloader
        self.valloader = valloader
 
    def fit(self, parameters, config):
        pass
 
    def evaluate(self, parameters, config):
        pass
