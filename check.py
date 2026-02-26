import torch
obj = torch.load("models/rnn.pt", map_location="cpu")
type(obj), hasattr(obj, "state_dict")