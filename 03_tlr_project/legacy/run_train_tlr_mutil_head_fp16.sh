################################ 配置文件编写说明 #############################################
# 1.参考其他配置文件的写法，config文件夹下除_base_外的每个文件夹代表一个模型，所有关于       #
#   这个模型的不同参数和结构都在这个文件夹下,每个配置文件只能继承自_base_里的配置.           #
# 2.尽可能继承_base_文件夹里对应的配置，只有需要改动的地方才需要加到配置到文件.              #
# 3.只有新的模型才在_base_文件夹里添加base模型，所有参数的改动都不要写入_base_文件.         #
# 4.每次训练时往本脚本添加对应的实验配置，按照格式写:#[时间 -- 基于base的改动. -- 维护人].   #
# 5.配置文件命名规则：模型_backbone_数据_改动.                                         #
# 6.base中model和dataset如果有相同参数，可用不同名字命名，否则出现重复定义.
# 7.每个配置文件中都需要加入一下几个字段，举例如下：
    # data = dict(samples_per_gpu=1)
    # total_epochs=100
    # runner = dict(type='EpochBasedRunner',max_epochs=total_epochs)
    # evaluation = dict(interval=10)
    # log_config = dict(interval=10)
    # checkpoint_config = dict(interval=10)                                       #
# 8.生成可视化结果需要重新写一个对应的配置文件，主要改三个部分：
   # 1.test_pipeline 中 LoadAnnotations3D 
   # 2.test_pipeline 中Collect3D', keys=['img', 'gt_bboxes', 'gt_bboxes_3d', 'gt_labels_3d']
   # 3.设置 dataset_type 为 xxPred类型
# 9.smoke需要加入train_pipeline和test_pipeline两个，需要设置attribte_label=FALSE属性
# 10.data字段用来配置batch_size大小，如果修改了pipeline,则需要添加，如果类别和默认不一致，也添加类别名。可参考
#    smoke/smoke_dla102_pytorch_dlaneck_gn-all_8x4_6x_nusc-mono3d_step20_class2_lr1e-4.py
# 11.pretrain 模型使用 load_from ='ckpts/fcos3d.pth'
# 12.中断后继续训练使用 resume_from = './work_dirs/detr3d_res101_bev/epoch_40.pth'
# 13.每个配置文件都用分隔符表示配置类型,按照顺序写，分别是：model，pipeline, train config，pretrain，fp16，optimizer，按需求配置，
#    如果除此之外还有新的配置需求，则在后面添加新的配置类型，用分割符表示，并更新当前文档
#################################################################################################
exper_dir=projects_2d/configs
################ YOLOX ##########################
# exper=yolox/yolox_s_8x8_300e_coco.py 
# exper=yolox/yolox_s_8x8_300e_hozon.py
################ CenterNet ##########################
# exper=yolox/yolox_s_8x8_300e_coco.py 
# exper=centernet/centernet_resnet18_140e.py
# exper=centernet/centernet_resnet18_140e_2688x672.py
# exper=centernet/centernet_resnet18_140e_1920x512_rgb.py
# exper=centernet/centernet_resnet18_140e_3840x1024.py
# exper=centernet/centernet_res18_hozon_20220907_960x672.py
# exper=centernet/centernet_res18_hozon_20220907_fisheye_1280x960.py
# exper=centernet/centernet_res18_hozon_20220928_driving_1920x1080.py
# exper=centernet/centernet_res18_hozon_20220928_fisheye_1280x960.py
# exper=centernet/centernet_res18_hozon_20220928_driving_1152x544.py
# exper=centernet/centernet_res18_hozon_20220928_fisheye_768x574.py
# exper=centernet/centernet_res18_hozon_20221107_driving_1152x544.py
################################## sparse rcnn ####################################
# exper=sparse_rcnn/sparse_rcnn_r101_fpn_1152x544_3x_hozon.py
# exper=sparse_rcnn/    sparse_rcnn_r50_fpn_3x_hozon_classdet.py
################################## deformable detr ################################
# exper=deformable_detr/deformable_detr_res18_hozon_20220928_driving.py
# exper=Tsr_Pole/yolo_base_tsr_hozon.py
exper=Tlr/Hozon_tlr_mutilhead_sequence_restraint.py
# exper=Tlr/e2e_tlr_two_sensorv12_13.py
##################################single train#####################################
# CUDA_VISIBLE_DEVICES=0
# bash tools/single_train_2d.sh ${exper_dir}/${exper}
##################################dist train#####################################
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# CUDA_VISIBLE_DEVICES=0,1,2,3
# CUDA_VISIBLE_DEVICES=0,1
# CUDA_VISIBLE_DEVICES=0
# CUDA_VISIBLE_DEVICES=0,1,2
# bash ./tools/dist_train.sh ${exper_dir}/${exper} 2
# TORCH_DISTRIBUTED_DEBUG=DETAIL bash ./tools/dist_train.sh ${exper_dir}/${exper} 8
# bash ./tools/dist_train.sh ${exper_dir}/${exper} 4
# bash ./tools/dist_train.sh ${exper_dir}/${exper} 1
bash ./tools/dist_train.sh ${exper_dir}/${exper} 8
sleep  10000000000000