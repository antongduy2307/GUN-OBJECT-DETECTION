import os
import sys
import kagglehub
import shutil
import src.custom_exception as custom_exception
import src.logger as logger
import src.config.data_ingestion_config as conf
import zipfile

log = logger.get_logger(__name__)

class DataIngestion:
    def __init__(self, dataset_name:str, target_dir:str):
        self.dataset_name = dataset_name
        self.target_dir = target_dir

    def create_raw_dir(self):
        raw_dir = os.path.join(self.target_dir, "raw")
        if not os.path.exists(raw_dir):
            try:
                os.makedirs(raw_dir)
                log.info(f"Create raw directory successfully")
            except Exception as e: 
                log.error(f"Error while creating raw directory")
                raise custom_exception.CustomException(e, sys)
        return raw_dir
    
    def extract_data(self,path:str, raw_dir:str):
        try:
            if path.endswith(".zip"):
                log.info("Extracting zip file")

                with zipfile.ZipFile(path, 'r') as zip_ref:
                    zip_ref.extractall(path)
                
            image_folder = os.path.join(path, 'Images')
            label_folder = os.path.join(path, 'Labels')
            
            if os.path.exists(image_folder):
                shutil.move(image_folder, os.path.join(raw_dir))
                log.info("Images folder moves directory")
            else:
                log.info("Directory doesn't exist")

            if os.path.exists(label_folder):
                shutil.move(label_folder, os.path.join(raw_dir))
                log.info("Labels folder moves directory")
            else:
                log.info("Directory doesn't exist")

        except Exception as e: 
                log.error(f"Error while extracting data")
                raise custom_exception.CustomException(e, sys)
        
    def download_data(self, raw_dir:str):
        try:
            path = kagglehub.dataset_download(self.dataset_name)
            log.info(f"Downloaded data from {path}")
            
            self.extract_data(path, raw_dir)

        except Exception as e:
            log.error("Error while downloading your data")
            raise custom_exception.CustomException(e, sys)
        
    def run(self):
        try:
            raw_dir = self.create_raw_dir()
            self.download_data(raw_dir)
            
        except Exception as e:
            log.error("Error while data ingestion")
            raise custom_exception.CustomException(e, sys)
        
if __name__ == "__main__":
    data_ingestion = DataIngestion(conf.DATASET_NAME, conf.TARGET_DIR)
    data_ingestion.run()
