import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import numpy as np
from .model import CrackModel

class CrackInference:
    def __init__(self, model_path, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrackModel()
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        # ImageNet Normalization used in your notebook
        self.transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Inverse normalization parameters for display/verification
        self.inv_normalize = T.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )

    def predict(self, image: Image.Image):
        """Runs inference on a PIL Image."""
        # Preprocess
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(img_tensor)
            # Apply Softmax to get probabilities
            probs = F.softmax(output, dim=1)
            conf, pred_class = torch.max(probs, 1)
        
        class_names = ['No Crack', 'Crack']
        return {
            "prediction": class_names[pred_class.item()],
            "confidence": round(conf.item(), 4),
            "class_id": pred_class.item()
        }