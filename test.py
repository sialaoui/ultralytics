from ultralytics.nn.tasks import RTDETRDetectionModel
m = RTDETRDetectionModel("ultralytics/cfg/models/custom/yolov8n_yolo_neck_rtdetr_head.yaml", verbose=True)
m.info()
#print(m.model)