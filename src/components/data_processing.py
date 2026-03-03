import os
import sys
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import src.custom_exception as custom_exception
import src.logger as logger

log = logger.get_logger(__name__)

class Gun_Data(Dataset):

    def __init__(self,root:str, device:str):
        self.image_path = os.path.join(root, "Images")
        self.label_path = os.path.join(root, "Labels")

        self.img_name = sorted(os.listdir(self.image_path))
        self.label_name = sorted(os.listdir(self.label_path))
        self.device = device

        log.info("Data Processing Initialized ...")

    def __getitem__(self,idx):
        try:
            log.info(f"Loading Data for index {idx}")

            #### Loading images

            image_path =  os.path.join(self.image_path , str(self.img_name[idx]))
            image = cv2.imread(image_path)
            img_rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB).astype(np.float32)

            img_res = img_rgb/255
            img_res = torch.as_tensor(img_res).permute(2,0,1)

            #### Loading labels

            label_name  = self.img_name[idx].rsplit('.',1)[0]+'.txt'
            label_path = os.path.join(self.label_path , str(label_name))

            if not os.path.exists(label_path):
                raise FileNotFoundError(f"Label file not found : {label_path}")
            
            target = {
                "boxes": torch.tensor([]),
                "area": torch.tensor([]),
                "image_id": torch.tensor([idx]),
                "label": torch.tensor([], dtype=torch.int64),
            }

            with open(label_path,"r") as label_file:
                l_count = int(label_file.readline())
                box=[list(map(int, label_file.readline().split())) for _ in range (l_count)]
                
                    

            if box:
                area = [(b[2]- b[0])*(b[3]-b[1]) for b in box]
                labels = [1] * len(box)


            target["boxes"] = torch.as_tensor(box)
            target["area"] =  torch.as_tensor(area)
            target["image_id"] = torch.as_tensor([idx])
            target["labels"] = torch.as_tensor(labels , dtype=torch.int64)

            img_res = img_res.to(self.device)
            for key in target:
                if isinstance(target[key] , torch.Tensor):
                    target[key] = target[key].to(self.device)

            return img_res,target
        except Exception as e:
            log.info("Data Processing failed")
            raise custom_exception.CustomException(e, sys)

    def __len__(self):
        return len(self.img_name)
    
if __name__ == "__main__":
    root_path = r"E:\mlops_project\guns_object_detection\artifacts\raw"
    device1 = 'cuda' if torch.cuda.is_available() else 'cpu'

    dataset = Gun_Data(root=root_path, device=device1)
    image, target = dataset[0]

    print("Image Shape: ", image.shape)
    print("Target Keys: ", target.keys())
    print("Bounding boxes: ", target['boxes'])