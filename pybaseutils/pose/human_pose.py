# -*- coding: utf-8 -*-
"""
    @Author : PKing
    @E-mail : 
    @Date   : 2023-09-04 09:37:34
    @Brief  :
"""
import cv2
import numpy as np
import numbers
from pybaseutils import image_utils, geometry_tools

# skeleton连接线，keypoint关键点名称，num_joints关键点个数
BONES = {
    "coco_person": {
        "skeleton": [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7],
                     [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]],
        "keypoint": [],
        "num_joints": 17,
    },
    "hand": {
        "skeleton": [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
                     [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
                     [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]],
        "keypoint": [],
        "num_joints": 21,
    }
}


class Pose(object):
    def __init__(self, keypt, score, boxes=[], image=None, threshold=0.5, target="coco_person"):
        """
        :param keypt: 关键点坐标,shape is (17,2)
        :param score: 关键点置信度,shape is (17,)
        :param boxes: 人体框(xmin,ymin,xmax,ymax)
        :param image: 图片
        :param threshold: 关键点置信度阈值，如果conf平均值小于该值，则check=False
        :param target: 默认目标为coco_person
        """
        self.keypt = np.asarray(keypt) if isinstance(keypt, list) else keypt
        self.score = np.asarray(score) if isinstance(score, list) else score
        self.boxes = boxes  # 人体框(xmin,ymin,xmax,ymax)
        self.image = image
        self.bones = BONES[target]['skeleton']
        self.nums = BONES[target]['num_joints']
        self.valid = self.nums == len(self.keypt)
        self.valid_body = self.valid
        if self.valid:
            body_up = [5, 6, 12, 11]
            self.valid_body = self.check_pose(self.keypt[body_up], self.score[body_up], th=threshold)
            self.valid = self.valid_body and self.check_pose(self.keypt, self.score, th=threshold)
        self.baseline = self.__baseline()
        self.front = self.check_face_front()  # 正向/背向镜头

    def __baseline(self):
        """计算身体的baseline，该长度作为人体的相对长度"""
        if not self.valid: return None
        dl = geometry_tools.compute_distance(self.keypt[5], self.keypt[11])
        dr = geometry_tools.compute_distance(self.keypt[6], self.keypt[12])
        d = (dl + dr) / 2
        return d

    def check_face_front(self, ):
        """
        正向/背向镜头
        :return:
        """
        r = False
        if self.valid:
            indexL = [6, 8, 10]
            indexR = [5, 7, 9]
            kptL = np.mean(self.keypt[indexL], axis=0)
            kptR = np.mean(self.keypt[indexR], axis=0)
            r = kptR[0] > kptL[0]  # 如果右边X坐标大于左边坐标，则是正向
        return r

    def neck(self, th=0.2, vis=False):
        """
        获得脖子关键点和box
        :param th: 置信度阈值
        :param vis:
        :return:
        """
        # 肩膀连线中心点作为脖子位置
        if self.valid:
            index = [5, 6]
            kpt = [np.mean(self.keypt[index], axis=0)]
            conf = [np.mean(self.score[index], axis=0)]
            r = (self.baseline * 0.2, self.baseline * 0.25)
            box = self.create_boxes(c=kpt[0], r=r)
            c = self.check_pose(kpt, conf, th=th)
        else:
            kpt, box, conf, c = [], [], [], False
        info = {"kpt": kpt, "box": box, "conf": conf, "check": c, "name": "neck"}
        if vis: self.draw_info(info=info, vis=vis)
        return info

    def body(self, th=0.2, vis=False):
        """
        获得全身关键点和box
        :param th: 置信度阈值
        :param vis:
        :return:
        """
        if self.valid:
            box = image_utils.points2boxes([self.keypt])[0]
            c = self.check_pose(self.keypt, self.score, th=th)
        else:
            box, c = [], False
        info = {"kpt": self.keypt, "box": box, "conf": self.score, "check": c, "name": "body"}
        if vis: self.draw_info(info=info, vis=vis)
        return info

    def body_upper(self, square=False, th=0.4, vis=False):
        """
        获得上半身关键点和box
        :param th: 置信度阈值
        :param vis:
        :return:
        """
        if self.valid:
            index = [5, 6, 12, 11]
            kpt = self.keypt[index]
            conf = self.score[index]
            box = image_utils.points2boxes([kpt])[0]
            c = self.check_pose(kpt, conf, th=th)
            if square: box = image_utils.get_square_bboxes([box], use_max=True)[0]
        else:
            kpt, box, conf, c = [], [], [], False
        info = {"kpt": kpt, "box": box, "conf": conf, "check": c, "name": "body_upper"}
        if vis: self.draw_info(info=info, vis=vis)
        return info

    def body_lower(self, square=False, th=0.4, vis=False):
        """
        获得下半身关键点和box
        :param th: 置信度阈值
        :param vis:
        :return:
        """
        if self.valid:
            index = [11, 12, 13, 14, 15, 16]
            kpt = self.keypt[index]
            conf = self.score[index]
            box = image_utils.points2boxes([kpt])[0]
            c = self.check_pose(kpt, conf, th=th)
            if square: box = image_utils.get_square_bboxes([box], use_max=True)[0]
        else:
            kpt, box, conf, c = [], [], [], False
        info = {"kpt": kpt, "box": box, "conf": conf, "check": c, "name": "body_lower"}
        if vis: self.draw_info(info=info, vis=vis)
        return info

    def hand_touch(self, box: list = [], th=0.2, vis=False):
        """
        手部与目标box有接触
        :param box:目标框(xmin,ymin,xmax,ymax)
        :param th: 置信度阈值
        :param vis:
        :return:
        """
        handL = self.handL(th=th, vis=False)
        handR = self.handR(th=th, vis=False)
        if self.valid:
            handL["iou"] = image_utils.get_box_iou(box, handL.get("box", []))
            handR["iou"] = image_utils.get_box_iou(box, handR.get("box", []))
        else:
            handL["iou"] = -1
            handR["iou"] = -1
        if vis:
            self.draw_info(info=handL, color=(255, 0, 0), vis=False, delay=1)
            self.draw_info(info=handR, color=(255, 0, 0), vis=False, delay=1)
            self.draw_info(info={"box": box, "name": "target"}, color=(0, 255, 0), vis=True, delay=0)
        return handL, handR

    def handL(self, th=0.2, vis=False):
        """
        获得左手关键点和box
        :param th: 置信度阈值
        :param vis:
        :return:
        """
        if self.valid:
            index = [8, 10]
            keypt = self.keypt[index]
            score = self.score[index]
            center = geometry_tools.extend_line(p1=self.keypt[8], p2=self.keypt[10], scale=(0.3, 0.3))
            boxes = self.create_boxes(c=center, r=self.baseline * 0.2)
            c = self.check_pose(keypt, score, th=th)
        else:
            keypt, boxes, score, c = [], [], [], False
        info = {"kpt": keypt, "box": boxes, "conf": score, "check": c, "name": "handL"}
        if vis: self.draw_info(info=info, vis=vis)
        return info

    def handR(self, th=0.2, vis=False):
        """
        获得右手关键点和box
        :param th: 置信度阈值
        :param vis:
        :return:
        """
        if self.valid:
            index = [7, 9]
            keypt = self.keypt[index]
            score = self.score[index]
            center = geometry_tools.extend_line(p1=self.keypt[7], p2=self.keypt[9], scale=(0.3, 0.3))
            boxes = self.create_boxes(c=center, r=self.baseline * 0.2)
            segms = image_utils.boxes2polygons([boxes])[0]
            valid = self.check_pose(keypt, score, th=th)
        else:
            keypt, boxes, score, c = [], [], [], False
        info = {"name": ["左手"], "boxes": boxes, "score": score, "segms": segms, "valid": valid}
        if vis: self.draw_info(info=info, vis=vis)
        return info

    def head(self, square=True, th=0.2, vis=False):
        """
        获得头部关键点和box
        :param square:
        :param th: 置信度阈值
        :param vis:
        :return:
        """
        if self.valid:
            index = [0, 1, 2, 3, 4]
            kpt = self.keypt[index]
            conf = self.score[index]
            box = image_utils.points2boxes([kpt])[0]
            c = self.check_pose(kpt, conf, th=th)
            if square: box = image_utils.get_square_bboxes([box], use_max=True)[0]
        else:
            kpt, box, conf, c = [], [], [], False
        info = {"kpt": kpt, "box": box, "conf": conf, "check": c, "name": "head"}
        if vis: self.draw_info(info=info, vis=vis)
        return info

    @staticmethod
    def check_pose(kpt, conf, th=0.2):
        """
        检测关键点的是否合法
        :param kpt:人体关键点
        :param conf:人体关键点置信度
        :param th:置信度阈值
        :return: True 合法；False 不合法
        """
        if isinstance(kpt, list): kpt = np.asarray(kpt)
        if isinstance(conf, list): conf = np.asarray(conf)
        if len(kpt) == 0: return False
        # 判断x，y是否合法，且置信度要超过一定阈值
        r = sum(kpt[:, 0] > 0) > 0 and sum(kpt[:, 1] > 0) > 0 and np.mean(conf) > th
        return r

    def draw_pose(self, vis=False):
        """
        :param skeleton:  关键点连接顺序
        :return:
        """
        image = image_utils.draw_key_point_in_image(self.image,
                                                    key_points=[self.keypt],
                                                    pointline=self.bones,
                                                    boxes=[self.boxes],
                                                    thickness=2,
                                                    vis_id=True)
        if vis: image_utils.cv_show_image("image", image)
        return image

    def draw_info(self, info: dict, color=(255, 0, 0), vis=False, delay=0):
        """
        :param info:
        :param vis:
        :return:
        """
        # kpt = info.get("kpt", [])
        box = [info.get("box", [])]
        name = [info.get("name", [])]
        boxes = [b for b in box if len(b) > 0]
        texts = [n for n in name if n]
        image = image_utils.draw_image_bboxes_text(self.image,
                                                   boxes=boxes,
                                                   boxes_name=texts,
                                                   thickness=2,
                                                   fontScale=1.0,
                                                   color=color,
                                                   drawType="simple")
        if vis: image_utils.cv_show_image(name[0], image, delay=delay)
        return image

    @staticmethod
    def create_boxes(c, r):
        """
        :param c: 中心点
        :param r: 半径(rw,rh)
        :return: (xmin,ymin,xmax,ymax)
        """
        if isinstance(r, numbers.Number): r = (r, r)
        return [c[0] - r[0], c[1] - r[1], c[0] + r[0], c[1] + r[1]]


def example():
    kpts = [[405.20834, 71.875, 0.9536487],
            [415.625, 61.458332, 0.96337986],
            [384.375, 61.458332, 0.9244619],
            [436.45834, 61.458332, 0.99999976],
            [363.54166, 71.875, 0.98517716],
            [488.54166, 165.625, 0.9580497],
            [321.875, 165.625, 0.87711847],
            [551.0417, 248.95833, 0.88645184],
            [248.95833, 259.375, 0.8369312],
            [561.4583, 342.70834, 0.8438214],
            [238.54167, 342.70834, 0.8260272],
            [457.29166, 394.79166, 0.8504467],
            [363.54166, 394.79166, 0.85016763],
            [467.70834, 571.875, 0.9571377],
            [363.54166, 561.4583, 0.929651],
            [467.70834, 738.5417, 0.9448692],
            [363.54166, 738.5417, 0.9097275]]
    kpts = np.asarray(kpts)
    conf = kpts[:, 2]
    kpt = kpts[:, 0:2]
    box = [0, 0, 800, 800]
    image_file = "pose.jpg"
    image = cv2.imread(image_file)
    p = Pose(kpt, conf, box, image=image, target="coco_person")
    # p = Pose([], [], [], img=image, target="coco_person")
    # p.draw_pose(vis=True)
    p.handR(vis=True)
    p.handL(vis=True)
    p.body_lower(vis=True)
    # p.head(vis=True)
    # p.neck(vis=True)
    # p.draw_pose(vis=True)


if __name__ == "__main__":
    example()
