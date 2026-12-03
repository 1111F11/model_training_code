import numpy as np
import matplotlib.pyplot as plt
from projects.mmdet3d_plugin.utils.hozon_data_script.hozon_data_utils_lanes import HozonDataLane
from argparse import ArgumentParser
from mmcv import Config
from tqdm import tqdm
import os
from pathlib import Path
class Polynomial(object):
    def __init__(self) -> None:
        self.t = np.linspace(0, 100, 100)
        self.y = np.linspace(-15, 15, 30)
        # self.p = self.set_polynomial_param()

    def points2polynomial(self, points):
        '''
        points: (N,3)
        polynomial: (N)
        '''
        # 对这组数据进行三次多项式拟合
        x = points[:,0]
        y = points[:,1]
        c = np.polyfit(x, y, 3)
        c = c[::-1]
        return c

    def func_poly(self, c, x):
        y = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3
        return y
    
    def show_curve(self, points_list, c_list, dst_file):
        plt.xticks(self.t)
        plt.yticks(self.y)
        plt.grid(axis='x')
        for points, c in zip(points_list,c_list):
            x = points[:,0]
            y = points[:,1]
            # 绘制拟合的多项式曲线
            plt.plot(x, y, '-bo', label='origin_data')
            y = self.func_poly(c, x)
            plt.plot(x, y, '-k', label='fit_poly')
            # c_string = str(round(c[0],2)) + ' ' + str(round(c[1],5)) + ' ' + str(round(c[2],5)) + ' ' + str(round(c[3],5))
            # c_string = str(round(c[2],5))
            c_string = 'c0_{:.2f}_c1_{:.2f}_c2_{:.5f}_c3_{:.2f}'.format(c[0], c[1], c[2], c[3])
            plt.text((x[0] + x[-1])/2, y[0] + 0.5, c_string)
        # plt.legend()
        # plt.show()
        # plt.waitforbuttonpress()
        plt.savefig(dst_file + '.png')
        plt.clf()
        plt.close('all')

    def show_many_curve(self, points_list, c_list, dst_file, noise_dict=None):
        # noise_c2 = noise_dict['noise_c2']
        # noise_translate = noise_dict['noise_translate']
        # noise_scale = noise_dict['noise_scale']
        fig = plt.figure()
        
        nrows = 4
        noise_c2 = 0.0005
        rand_prob = np.random.rand() * 2 - 1.0 #(-1,1)
        for i in range(nrows):
            plt.subplot(nrows,1,i+1)    #plt.subplot(3, 4, 1)
            for c in c_list:
                c[2] += rand_prob * noise_c2
            fig.suptitle(str(rand_prob * noise_c2))
            self.show_curve(points_list, c_list, dst_file)

        plt.savefig(dst_file + '.png')
        plt.clf()
        plt.close('all')

    def show_histogram(self, c_list, dst_folder):
        c_array = np.array(c_list) # (N,4)
        bin_map = [
            np.arange(-10, 10, 0.2),
            np.arange(-0.03, 0.03, 0.01),
            np.arange(-0.00001, 0.00001, 0.0001),
            np.arange(-1e-3, 1e-3, 1e-3)
        ]
        for i in range(4):
            c_i = c_array[:,i]
            plt.hist(c_i, bins=bin_map[i])
            plt.savefig('{}/c_{}.png'.format(dst_folder, i))
            plt.clf()
            plt.close('all')

if __name__ == "__main__":
    # parser = ArgumentParser()
    # parser.add_argument('root_dir', help='image_folder')
    # parser.add_argument('date_folder', help='image_folder')
    # parser.add_argument('config', help='Config file')
    # args = parser.parse_args()
    dst_folder = 'visual_polyline_lanes'
    config = '/home/lengjing/Documents/dl_framework/projects/configs/bevlane_1/bevlane_1_0706/bevlane_1_r50_l3h4_2v_range100_0706_678911.py'
    cfg = Config.fromfile(config)
    #------------------- get data -----------------
    data = HozonDataLane(cfg, nviews=2)
    poly = Polynomial()
    c_list_total = []
    for i in tqdm(range(data.get_frame_nums())):
        example = data.get_example(i)
        lanes = data.get_gt_lanes(i)
        image_path = data.get_image_path(i)
        batch_folder = image_path[0].rsplit('/',4)[1]
        frame_name = image_path[0].rsplit('/',2)[1]
        dst_file = os.path.join(dst_folder, batch_folder, frame_name)
        Path(dst_folder, batch_folder).mkdir(parents=True, exist_ok=True)
        lanes = lanes.numpy()[:,0,...]
        c_list = []
        for lane in lanes:
            c = poly.points2polynomial(lane)
            c_list.append(c)
        poly.show_curve(lanes, c_list, dst_file)
        # poly.show_many_curve(lanes, c_list, dst_file)
        
        c_list_total.extend(c_list)

        poly.show_histogram(c_list_total, dst_folder)
