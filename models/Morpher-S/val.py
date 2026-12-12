from ultralytics import YOLO

model = YOLO('runs/segment/train/weights/last.pt')

results = model.predict(
    source="",
    batch=2,
    conf=0.25,
    iou=0.6,
    imgsz=640,
    half=False,
    max_det=300,
    vid_stride=1,
    stream_buffer=False,
    visualize=False,
    augment=False,
    agnostic_nms=False,
    classes=None,
    retina_masks=False,
    embed=None,
    show=False,
    save=True,
    save_frames=False,
    save_txt=True,
    save_conf=False,
    save_crop=False,
    show_labels=True,
    show_conf=True,
    show_boxes=True,
    line_width=None,
    device='0'
)
