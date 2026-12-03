# st_map = ['arrow_straight', 'un_straight', 'empty ']
# lf_map = ['arrow_left', 'un_left', 'empty']
# right_map = ['yes', 'unknown', 'empty']
# yellow_map = ['yes', 'unknown', 'empty']
# broadcategory_num2name = { 0 : 'unempty', 1 : 'empty'}
# turn_around_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
# left_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
# straight_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
# right_num2name = {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'}
# demo_type_names = [{ 0 : 'Yes traffic light', 1 : 'No traffic light'}, 
#               {0 : 'allow turn round', 1 : 'turn round waring', 2 : 'prohibit turn round',  -1 : 'ignore'},
#               {0 : 'allow turn left', 1 : 'turn left waring', 2 : 'prohibit turn left',  -1 : 'ignore'},
#               {0 : 'allow straight', 1 : 'straight waring', 2 : 'prohibit straight',  -1 : 'ignore'},
#               ]
# demo_vis_e2etlr_type_names = ['traffic light', 'road turn round', 'turn left', 'straight']

### normal_onnx_tlr_bin_mutilhead_e2e_sf ###
e2e_type_names = ['broadcategory', 'turn_around', 'left', 'straight', 'right']
e2e_type_id2names = [{ 0 : 'unempty', 1 : 'empty'}, 
              {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'},
              {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'},
              {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore'},
              {0 : 'green', 1 : 'yellow', 2 : 'red',  -1 : 'ignore', 3 : 'empty',},
              ]
tlr2d_color_map = [(0,0,255), (0,255,255), (0,255,0), (255,255,0)]  
demo_vis_tlr2d_type_names = ['Red_Turn_right', 'Red_Straight', 'Red_Turn_left', 'Red_Circle', 'Red_Turn_around', 
    'Red_Allow_through', 'Red_Non_passage', 'Yellow_Turn_right',  'Yellow_Straight', 'Yellow_Turn_left', 'Yellow_Circle', 'Yellow_Turn_around', 
    'Yellow_Allow_through',  'Yellow_Non_passage', 'Green_Turn_right',  'Green_Straight', 'Green_Turn_left', 'Green_Circle', 'Green_Turn_around', 
    'Green_Allow_through',  'Green_Non_passage']
demo_color_map_tlr = {
        'tlr_point': (0, 255, 0),
        'tlr_bbox': (0, 0, 255),
        'tlr_text': (255, 0, 0),
        'tlr_position': (0, 255, 255),
        'crop_region': (0, 255, 255),
        }

vis_tlr2d_mutilclass_type_names = ['Vehicle', 'Non_vehicle', 'Pedestrian', 'Unknown']
vis_tlr2d_mutilclass_type_names_simple = ['V', 'N', 'P', 'U']
vis_tlr2d_subclass_shape_names = ['Turn_right', 'Straight', 'Turn_left', 'Circle', 'Turn_around', 'Allow_through', \
                'Non_passage', "empty", 'unclear']
vis_tlr2d_subclass_color_names = ['Red', 'Yellow', 'Green', 'empty', 'unclear']