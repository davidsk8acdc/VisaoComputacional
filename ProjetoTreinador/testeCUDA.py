import torch
print(torch.cuda.is_available())  # deve retornar True
print(torch.cuda.get_device_name(0))  # deve mostrar "NVIDIA GeForce RTX 3050"
