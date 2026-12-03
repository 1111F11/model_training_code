_base_ = [
    '../_base_/datasets/hozon/hozon_mono2d_yolov3_dataset.py',
    '../_base_/models/yolov3.py',
    '../_base_/schedules/mmdet_schedule_1x.py',
    '../_base_/default_runtime.py']

##################################### model #############################
model = dict(bbox_head=dict(num_classes=2))

##############################train config #################################
base_batch_size=8
data = dict(samples_per_gpu=8)
max_epochs=1000
runner = dict(type='EpochBasedRunner',max_epochs=max_epochs)
num_last_epochs = 15
interval = 10
evaluation = dict(
    interval=20,
    save_best='auto',
    dynamic_intervals=[(max_epochs - num_last_epochs, 1)],
    metric='bbox')
log_config = dict(interval=50)
checkpoint_config = dict(interval=15)  # 保存模型权重的间隔是 1 轮

