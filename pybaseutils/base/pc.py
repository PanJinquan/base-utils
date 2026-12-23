"""
# --------------------------------------------------------
# @Author : Pan
# @E-mail : 
# @Date   : 2026-10-29 12:21:07
# @Brief  : 摄像头/视频生产者(Producer)和消费者(Consumer)
# --------------------------------------------------------
"""
import os
import numpy as np
import time
import threading
import traceback
import queue
from typing import List, Dict, Callable
from pybaseutils import file_utils, time_utils
from pybaseutils.cvutils import video_utils, camera
from pybaseutils.base import list_queue


class ProducerConsumer(object):
    def __init__(self, timeout=3, **kwargs):
        """
        数据流： 生产者生产数据(producer) -> 生产者数据处理(producer_task) -> 生产者队列缓存(pro_que) ->
                消费者获得数据(consumer) -> 消费者数据处理(consumer_task) -> 消费者队列缓存(con_que) ->
                输出任务处理(output_task)
        队列设置：添加数据设置为阻塞，timeout=None以保证数据不丢失；获得队列数据设置超时timeout秒，以避免空队列长期阻塞。
        :param timeout: 超时时间
        :param kwargs:  配置参数
        {
            "wsize": 10,                 # 获得数据的窗口大小(相当于batch_size)
            "step": 1,                   # 数据窗口滑动步长
            "log_freq": 1,               # 日志打印频率,
            # TODO 以下是摄像头/视频参数配置，仅在producer中有使用
            "video": "video.mp4",        # 视频ID或者视频文件
            "size": (1920, 1080),        # 图像分辨率(w,h)， size=()表示原始分辨率
            "scale": 1.0,                # 图像缩放倍率
            "fps": 10,                   # 抽帧频率
            "input_format": "yuyv422",   # 摄像头输入格式 "mjpeg"、"yuyv422"
        }
        """
        self.timeout = timeout
        self.tag = self.__class__.__name__
        self.log = kwargs.get('log', print) if kwargs.get('log', print) else print
        self.cfg = {"step": 1, "wsize": 10, **kwargs}
        # 数据流： 生产者数据处理--> 生产者队列缓存 --> 消费者数据处理 --> 消费者队列缓存 --> 发送任务循环处理。
        self.pro_que: list_queue.Queue = None  # 生产者队列数据
        self.con_que: list_queue.Queue = None  # 消费者队列数据
        self.pro_thr: threading.Thread = None  # 生产者任务线程
        self.con_thr: threading.Thread = None  # 消费者任务线程
        self.out_thr: threading.Thread = None  # 发送任务循环处理
        self.state: int = 0  # TODO
        self.state_info = {-1: '正在终止producer&consumer', 0: 'producer&consumer已终止', 1: 'running'}
        self.count = 0  # 计数

    def start(self, **kwargs):
        """开始生产者和消费者任务"""
        if self.running(): return  # TODO 系统正在运行中，不能重复启动
        self.state = 1
        self.cfg = {**self.cfg, **kwargs}
        self.pro_que = list_queue.Queue(maxsize=self.cfg['wsize'] * 2)  # 生产者队列数据
        self.con_que = list_queue.Queue(maxsize=self.cfg['wsize'] * 2)  # 消费者队列数据
        # 生产者任务线程
        self.pro_thr = threading.Thread(target=self.producer, kwargs=self.cfg)
        self.pro_thr.daemon = True
        self.pro_thr.start()
        # 消费者任务线程
        self.con_thr = threading.Thread(target=self.consumer, kwargs=self.cfg)
        self.con_thr.daemon = True
        self.con_thr.start()
        # 输出任务线程
        self.out_thr = threading.Thread(target=self.outputer, kwargs=self.cfg)
        self.out_thr.daemon = True
        self.out_thr.start()

        self.count = 0
        self.log("{:10s} start success  ={}".format(self.tag, self.cfg))

    def busy(self):
        """判断生产者队列是否已满"""
        if self.pro_que:
            return self.pro_que.qsize() >= self.pro_que.maxsize
        return False

    def running(self):
        """获得系统运行状态"""
        return self.state == 1

    def stop(self, **kwargs):
        """终止生产者和消费者"""
        self.count = 0
        self.state = -1
        self.log("{:10s} stop   operation".format(self.tag))
        try:
            if self.pro_thr: self.pro_thr.join(timeout=self.timeout + 1)
        except Exception as e:
            traceback.print_exc()
        self.pro_thr = None
        self.log("{:10s} stop   producer   ={}".format(self.tag, self.pro_thr))

        try:
            if self.con_thr: self.con_thr.join(timeout=self.timeout + 1)
        except Exception as e:
            traceback.print_exc()
        self.con_thr = None
        self.log("{:10s} stop   consumer   ={}".format(self.tag, self.con_thr))

        try:
            if self.out_thr: self.out_thr.join(timeout=self.timeout + 1)
        except Exception as e:
            traceback.print_exc()
        self.out_thr = None
        self.log("{:10s} stop   outputer   ={}".format(self.tag, self.out_thr))
        self.state = 0
        if self.pro_que: self.pro_que.clear()
        if self.con_que: self.con_que.clear()

    def outputer(self, **kwargs):
        """输出任务处理"""
        self.log("{:10s} run outputer   ={}".format(self.tag, self.out_thr))
        while True:
            if self.state <= 0: break
            item = self.con_que.pop(block=True, timeout=self.timeout)  # 获得消费者返回的数据
            if item: self.output_task(item, **kwargs)
        self.log("{:10s} finish outputer={}".format(self.tag, self.out_thr))

    def output_task(self, item, **kwargs):
        """输出任务处理"""
        self.log("output", item)
        return item

    def consumer_tasks(self, items: List, **kwargs):
        """
        消费者数据处理函数(多个)
        :param items: 生成者发送的数据，List,数量由wsize确定,items=[item,item,...]
        :param kwargs:
        :return: 处理结果
        """
        result = [self.consumer_task(item, **kwargs) for item in items]
        return result

    def consumer_task(self, item: Dict, **kwargs):
        """
        消费者数据处理函数(单个)
        p0生产者读取视频前的时间戳，ps生产者读取视频后的时间戳,pn生产者发送给消费者后的时间
        cs消费者接收到数据的时间戳，cn消费者处理完数据的时间戳
        :param item: 生成者发送的数据，
        :return: 处理结果
        """
        time_utils.cpu_elapse(1.0)  # 模拟CPU计算耗时
        result = "consumer_task" + file_utils.get_time(format="s")
        self.log(f"{self.tag:10s} {result},item={item.keys()},q={self.pro_que.qsize()},c={self.con_que.qsize()}")
        return result

    def consumer(self, **kwargs):
        """
        消费者获得数据
        :param kwargs:
        :return:
        """
        self.log("{:10s} run consumer   ={}".format(self.tag, self.con_thr))
        while True:
            try:
                if self.state <= 0: break
                # item = self.queue.pop() # 返回一个元素
                items = self.pro_que.get_window(self.cfg['wsize'], step=self.cfg['step'], block=True,
                                                timeout=self.timeout)
                if not items: continue
                # print("window=", [d['count'] for d in items])
                cs = time.time()  # 消费者接收到数据的时间戳
                outs = self.consumer_tasks(items, **self.cfg)
                if isinstance(outs, dict): outs = [outs]
                for out in outs:  # 将处理后的数据发送到消费者队列缓存
                    if not self.add_item(self.con_que, out):  # 有限超时发送，队列满且系统停止时退出
                        break
                cn = time.time()  # 消费者处理完数据的时间戳
                count = [item['count'] for item in items]
                for c in count:
                    if c % self.cfg['log_freq'] == 0:
                        co = [f"{co:06d}" for co in count]
                        self.print("consumer", co, elapse=f'csn={self.elap(cn, cs)}')
                        break
            except Exception as e:
                traceback.print_exc()
        if self.con_que: self.con_que.clear()
        self.state = 0
        self.log("{:10s} finish consumer   ={}".format(self.tag, self.con_thr))

    def producer_task(self, item: Dict, **kwargs):
        """
        生产者数据处理函数
        :param item: 生成者发送的数据，List,数量由wsize确定,{'frame', 'size', "count", 'duration', 'time'}
        :return: 处理结果
        """
        return item

    def add_item(self, que, item, block=True):
        """向队列写入数据。队列满时使用有限超时重试，系统停止时返回 False"""
        while True:
            try:
                que.put(item, block=block, timeout=self.timeout)
                return True  # 写入成功
            except queue.Full:
                if self.state <= 0:
                    return False  # 系统停止时返回 False

    def producer(self, video: str | int, block=True, **kwargs):
        """
        生产者生产数据
        :param video:
        :param block:  是否阻塞，阻塞不会丢弃队列数据，非阻塞即实时处理，会丢弃队列数据
        :param kwargs:
        :return:
        """
        self.log("{:10s} block          ={}".format(self.tag, block))
        self.log("{:10s} config         ={}".format(self.tag, self.cfg))
        self.log("{:10s} run producer   ={}".format(self.tag, self.pro_thr))
        if file_utils.is_number(str(video)): video = video_utils.get_usb_camera(int(video))  # 获取当前系统中连接的USB摄像头索引
        cap = camera.CameraCapture(video=video, size=self.cfg['size'], scale=self.cfg['scale'], fps=self.cfg['fps'],
                                   input_format=self.cfg['input_format'])
        # TODO 主线程处理视频帧
        while True:
            try:
                # TODO p0生产者读取视频前的时间戳，ps生产者读取视频后的时间戳,pn生产者发送给消费者后的时间
                p0 = time.time()
                ret, frame = cap.read()
                ps = time.time()
                if self.state <= 0 or not ret:
                    cap.stop()
                    break
                size = [frame.shape[1], frame.shape[0]]  # 视频帧的宽度和高度
                item = {'frame': frame, 'size': size, "count": self.count, 'duration': cap.duration, 'time': ps}
                item = self.producer_task(item)
                # TODO 生产者队列缓存（有限超时，队列满时不会无限阻塞，便于 stop() 终止）
                if not self.add_item(self.pro_que, item, block=block):
                    cap.stop()
                    break
                pn = time.time()
                if self.count % self.cfg['log_freq'] == 0:
                    self.print("producer", [f"{self.count:06d}"], f'p0s={self.elap(ps, p0)} p0n={self.elap(pn, p0)}')
            except Exception as e:
                traceback.print_exc()
            finally:
                self.count += 1
        if self.pro_que: self.pro_que.clear()
        self.state = 0
        self.log("{:10s} finish producer   ={}".format(self.tag, self.pro_thr))
        return 0

    @staticmethod
    def elap(t1, t0):
        """计算耗时"""
        return f"{(t1 - t0) * 1000:.0f}ms"

    def print(self, name, count, elapse):
        self.log(f'{self.tag:10s} {name} id={count} '
                 f'p={self.pro_que.qsize()} c={self.con_que.qsize()} '
                 f'{elapse}')


if __name__ == '__main__':
    cfg = {
        "video": "data/video/test-video.mp4",
        "fps": 5,
        "wsize": 5,  #
        "step": 6,  #
        # "size": (1920, 1080),
        # "size": (1280, 720),
        "size": (),
        "scale": 1.0,
        "log_freq": 1,  # 日志打印频率,
        # "input_format": "mjpeg",  # 摄像头输入格式 "mjpeg"、"yuyv422"
        "input_format": "yuyv422",  # 摄像头输入格式 "mjpeg"、"yuyv422"
    }
    pc = ProducerConsumer(log=print, **cfg)
    pc.start(**cfg)
    time.sleep(2000)
    pc.stop()
    time.sleep(2)
    print("done")
