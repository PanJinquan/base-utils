# -*- coding: utf-8 -*-
"""
# --------------------------------------------------------
# @Author : Pan
# @E-mail :
# @Date   : 2025-12-12 14:23:50
# @Brief  :
# --------------------------------------------------------
"""
import os
import cv2
import numpy as np
import math
import time as timelib
import subprocess
from typing import Callable
from tqdm import tqdm
from pybaseutils import image_utils, file_utils
from pybaseutils.cvutils import frame_record

VIDEO_POSTFIX = ['*.mp4', '*.avi', '*.mov', "*.flv"]

get_video_capture = image_utils.get_video_capture
get_video_info = image_utils.get_video_info
get_video_writer = image_utils.get_video_writer


def get_usb_camera(video=-1, max_index=50):
    """
     即可；‘’fuser /dev/video31  # 查看视频设备是否被占用
     、
    获取当前系统中连接的USB摄像头索引。
    :param video: 视频路径或摄像头索引,默认值为-1表示自动检测。当video>=0时,不进行检测，直接返回video。
    :param max_index: 最大检测索引范围,默认值为50。
    :return: 一摄像头索引,camera=-1表示未检测到摄像头。
    """
    if video >= 0: return video
    print("正在检测USB摄像头ID...")
    camera = -1
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        ret, frame = cap.read()
        if cap.isOpened() and ret:  # TODO 如果能正常打开摄像头,且能读取到视频帧,则认为是摄像头索引
            camera = i
            cap.release()
            break
        cap.release()
    if camera < 0:
        print("未检测到USB摄像头ID={}".format(camera))
    else:
        print("检测到USB摄像头ID={}".format(camera))
    return camera


def merge_video(video1, video2, output="./output.mp4"):
    """
    视频拼接
    :param video1:
    :param video2:
    :param output:
    :return:
    """
    cmd = f'ffmpeg -i {video1} -i {video2} -filter_complex "[0:v:0][1:v:0]concat=n=2:v=1:a=0[outv]" -map "[outv]" {output}'


def video2gif(video_file, gif_file=None, func=None, interval=1, fps=-1, use_pil=False, vis=True, **kwargs):
    """
    将视频文件直接转为GIF图像
    :param video_file: 输入视频文件
    :param gif_file: 保存GIF图文件
    :param func:
    :param interval: 视频抽帧间隔
    :param fps: gif图的播放帧率
    :param use_pil: True使用PIL库生成GIF图，文件小，但质量较差
                    False使用imageio库生成GIF图，文件大，但质量较好
    :param vis:
    :return:
    """
    name = os.path.basename(video_file).split(".")[0]
    if not gif_file:  gif_file = os.path.join(os.path.dirname(video_file), name + ".gif")
    if not os.path.exists(gif_file): file_utils.create_file_path(gif_file)
    width, height, num_frames, _fps = get_video_info(video_file, **kwargs)
    video_cap = video_iterator(video_file, save_video=None, interval=interval, **kwargs)
    frames = []
    for data_info in video_cap:
        frame = data_info["frame"]
        if func: frame = func(frame)
        if vis:  image_utils.cv_show_image("frame", frame, use_rgb=False, delay=10)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    fps = _fps / interval if fps <= 0 else fps
    if use_pil:
        image_utils.frames2gif_by_pil(frames, gif_file=gif_file, fps=fps, loop=0)
    else:
        image_utils.frames2gif_by_imageio(frames, gif_file=gif_file, fps=fps, loop=0)


def get_video_sampling(freq, time, fps, random=False):
    """
    根据抽帧频率和时间范围，获得抽帧时间点和索引
    :param freq: 抽帧频率
    :param time: time: 开始播放时间time[0]，结束播放时间time[1]，单位秒S
    :param fps: 视频帧率FPS
    :param random: 是否随机抽帧(在每一秒内随机抽freq帧)
    :return: times,index
    """
    if freq <= 0: freq = fps
    if random:
        times = []
        tange = np.arange(time[0], math.ceil(time[1]) + 1e-6, 1)
        for i in range(len(tange) - 1):
            t = np.random.uniform(tange[i], tange[i + 1], size=freq)
            t = np.sort(t)
            times.append(t)
        times = np.concatenate(times)
        # times = np.sort(np.random.uniform(time[0], time[1], size=freq))
    else:
        times = np.arange(time[0], time[1], 1 / freq)  # (
        # 开始时间, 结束时间, 抽帧时间间隔)
    index = times * fps
    index = index.astype(int)
    return times, index


def load_video(video_file, size, freq=-1, nums=-1, time=(0, -1), use_rgb=False, pad=False, shuffle=False):
    """
    加载视频文件，返回视频抽帧图像数据列表
    :param video_file:
    :param freq: 抽帧频率，默认值为视频帧率FPS
    :param nums: 返回帧数,-1表示不限制返帧数
    :param size: 帧图像大小，默认值为视频原始大小
    :param time: 设置时间范围，默认值为(0, -1)，表示播放所有视频帧
    :param use_rgb:
    :param pad:
    :return:
    """
    time = list(time)
    video_cap = get_video_capture(video_file)
    width, height, numFrames, fps = get_video_info(video_cap, disp=False)
    if time[1] < 0: time[1] = numFrames / fps
    time[1] = min(time[1], numFrames / fps)
    video_times, video_index = get_video_sampling(freq, time, fps, random=shuffle)
    # TODO 居中裁剪
    if nums > 0:  # TODO 时间轴居中截取
        clip = (int(len(video_index) / 2 - nums / 2), int(len(video_index) / 2 + nums / 2))
        clip = (max(clip[0], 0), min(clip[1], len(video_index)))
        video_index = video_index[clip[0]:clip[1]]
        video_times = video_times[clip[0]:clip[1]]
    frames = []
    for t, count in zip(video_times, video_index):
        video_cap.set(cv2.CAP_PROP_POS_FRAMES, count)
        ret, frame = video_cap.read()
        if not ret: break
        if size and pad:
            frame = image_utils.resize_image_padding(frame, size=size)
        elif size:
            frame = image_utils.resize_image(frame, size=size)
        if use_rgb: frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        data_info = {"count": count, "time": t, "frame": frame, "w": w, "h": h, "fps": fps}
        frames.append(data_info)
    video_cap.release()
    if nums > 0:  # TODO 补充或裁剪nums
        frames = (frames + [frames[-1]] * max(0, nums - len(frames)))[:nums]
    return frames


def video2frames(video_file, out_dir=None, task: Callable = None, interval=1, size=(), freq=0,
                 vis=False, delay=10, **kwargs):
    """
    video_iterator(video_file: int | str, save_video: str or int = None, interval=1, size=(), freq=0,
                   task: Callable = None, vis=False, **kwargs):
    视频抽帧图像
    :param video_file: 视频文件
    :param out_dir: 保存抽帧图像的目录,os.path.join(os.path.dirname(video_file), name)
                    当out_dir为None时，返回抽帧图像数据列表
    :param task: 回调函数，对每一帧图像进行处理
    :param interval: 保存间隔
    :param vis: 是否可视化显示
    :return:
    """
    video_cap = video_iterator(video_file, save_video=None, interval=interval, size=size, freq=freq, **kwargs)
    filename = None
    if out_dir:
        name = os.path.basename(video_file).split(".")[0]
        # out_dir = os.path.join(os.path.dirname(video_file), name)
        prefix = kwargs.get("prefix", "")
        filename = "{}_{}".format(prefix, name) if prefix else name
    frames = []
    for data_info in video_cap:
        frame = data_info["frame"]
        count = data_info["count"]
        if task: frame = task(frame)
        if vis: image_utils.cv_show_image("frame", frame, use_rgb=False, delay=delay)
        if filename:
            frame_file = os.path.join(out_dir, "{}_{:0=5d}.jpg".format(filename, count))
            cv2.imwrite(frame_file, frame)
            data_info["file"] = frame_file
        if not out_dir: frames.append(data_info)
    return frames


def video2frames_similarity(video_file, out_dir=None, func=None, prefix="", interval=1, thresh=0.3, vis=True, **kwargs):
    """
    视频抽帧图像
    :param video_file: 视频文件
    :param out_dir: 保存抽帧图像的目录
    :param func: 回调函数，对每一帧图像进行处理
    :param interval: 保存间隔
    :param vis: 是否可视化显示
    :return:
    """
    rec = frame_record.StatusRecord()
    name = os.path.basename(video_file).split(".")[0].replace("-", "_")
    if prefix: name = f"{prefix}_{name}"
    if not out_dir:  out_dir = os.path.join(os.path.dirname(video_file), name)
    video_cap = get_video_capture(video_file)
    width, height, num_frames, fps = get_video_info(video_cap, **kwargs)
    if not os.path.exists(out_dir): os.makedirs(out_dir)
    count = 0
    last_frame = None
    frame_files = []
    while True:
        if count % interval == 0:
            # 设置抽帧的位置
            video_cap.set(cv2.CAP_PROP_POS_FRAMES, count)
            isSuccess, curr_frame = video_cap.read()
            if not isSuccess or 0 < num_frames < count: break
            if func: curr_frame = func(curr_frame)
            if last_frame is None:
                last_frame = curr_frame.copy()
            diff = rec.get_frame_similarity(curr_frame, last_frame, size=(256, 256), vis=False)
            if diff > thresh:
                frame_file = os.path.join(out_dir, "{}_{:0=6d}.jpg".format(name, count))
                last_frame = curr_frame.copy()
                cv2.imwrite(frame_file, curr_frame)
                frame_files.append(frame_file)
            if vis:
                text = "TH={},diff={:3.3f}".format(thresh, diff)
                image = image_utils.draw_text(curr_frame, point=(10, 100), color=(0, 255, 0),
                                              text=text, drawType="simple")
                image = image_utils.cv_show_image("image", image, delay=5)
        count += 1
    video_cap.release()
    cv2.destroyAllWindows()
    return frame_files


def frames2video(image_dir, video_file=None, func=None, size=None, postfix=["*.png", "*.jpg"], interval=1, fps=30,
                 vis=True):
    """
    将抽帧图像转为视频文件(*.mp4)
    :param image_dir:抽帧图像路径
    :param video_file: 保存的视频文件
    :param func: 回调函数，对每一帧图像进行处理
    :param postfix:
    :param interval:
    :param fps:
    :param vis:
    :return:
    """
    if isinstance(image_dir, list):
        image_list = image_dir
    else:
        image_list = file_utils.get_files_list(image_dir, postfix=postfix)
        image_list = sorted(image_list)
    if not video_file:
        video_file = os.path.join(image_dir) + "_{}.mp4".format(file_utils.get_time('p'))
    if len(image_list) == 0: return
    if not size:
        height, width = cv2.imread(image_list[0]).shape[:2]
    else:
        width, height = size
    video_writer = get_video_writer(video_file, width, height, fps)
    for count, image_file in tqdm(enumerate(image_list)):
        if count % interval == 0:
            frame = cv2.imread(image_file)
            if func:
                frame = func(frame)
            else:
                frame = image_utils.resize_image_padding(frame, size=(width, height))
            if vis:
                image_utils.cv_show_image("frame", frame, use_rgb=False, delay=30)
            video_writer.write(frame)
    video_writer.release()
    cv2.destroyAllWindows()


def video2video(video_file: int or str, save_video: str or int, interval=1, size=(), freq=0, task: Callable = None,
                vis=True, **kwargs):
    """
    转换视频格式
    :param video_file: *.avi,*.mp4,...
    :param save_video: *.avi
    :param interval: 间隔
    :return:
    """
    video_capture(video=video_file, save_video=save_video, interval=interval, size=size, freq=freq, task=task,
                  vis=vis, **kwargs)


convert_video_format = video2video


def resize_video(video_file, save_video, size=(), start=0, interval=1, vis=True, delay=20, **kwargs):
    """
    转换视频格式
    :param video_file: *.avi,*.mp4,...
    :param save_video: *.avi
    :param interval: 间隔
    :param start:
    :return:
    """
    video_cap = get_video_capture(video_file)
    width, height, num_frames, fps = get_video_info(video_cap, **kwargs)
    frame = np.zeros(shape=(height, width), dtype=np.uint8)
    frame = image_utils.resize_image(frame, size=size)
    height, width = frame.shape[:2]
    video_writer = get_video_writer(save_video, width, height, fps)
    # freq = int(fps / detect_freq)
    count = start
    while True:
        # if count % interval == 0:
        if count % interval == 0 and count > 0:
            # 设置抽帧的位置
            video_cap.set(cv2.CAP_PROP_POS_FRAMES, count)
            isSuccess, frame = video_cap.read()
            if not isSuccess or 0 < num_frames < count: break
            frame = image_utils.resize_image(frame, size=size)
            if vis: image_utils.cv_show_image("frame", frame, use_rgb=False, delay=delay)
            video_writer.write(frame)
        count += 1
    video_cap.release()
    video_writer.release()


def video_capture(video: int or str, save_video: str or int = None, interval=1, size=(), freq=0,
                  task: Callable = None, vis=True, **kwargs):
    """
    读取摄像头或者视频流
    :param video: String 视频文件，如*.avi,*.mp4,...
                       Int 摄像头ID，如0，1，2
    :param save_video: 保存task视频处理后的结果
    :param interval: 抽帧处理间隔
    :param freq: 抽帧频率，当freq>0，表示interval=int(fps / freq)
    :param task: 回调函数： def task(frame, **kwargs)
    :param kwargs:回调函数输入参数,
                 delay: 控制显示延时
                 title: 控制显示窗口名
    :return:
    """
    video = file_utils.str2number(video)
    if isinstance(video, str) and os.path.isfile(video):
        assert os.path.exists(video), f"video={video}"
    cap = image_utils.get_video_capture(video, fps=None)
    w, h, num_frames, fps = image_utils.get_video_info(cap, **kwargs)
    clip_time = kwargs.get("clip_time", tuple())  # TODO 开始播放时间time[0]，结束播放时间time[1]，单位秒S
    clip_index = kwargs.get("clip_index", tuple())  # TODO 开始播放位置clip[0]，结束播放位置clip[1]
    start, end = 0, -1
    if clip_time and fps > 0:
        start, end = int(clip_time[0] * fps), int(clip_time[1] * fps)
    elif clip_index:
        start, end = int(clip_index[0]), int(clip_index[1])
    end = min(end, num_frames) if end > 0 else num_frames  # TODO 当num_frames<0时，使用0<end<count继续播放
    interval = fps if interval == -1 else interval  # 当interval=-1，表示interval=fps,即一秒一帧
    interval = int(fps / freq) if freq > 0 else interval
    save_fps = max(kwargs.get("speed", 1) * fps // interval, 1)
    save_fps = kwargs.get("save_fps", save_fps)
    count = 0
    video_writer = None
    while True:
        ret, frame = cap.read()
        if count % interval == 0 and count >= start:
            # TODO 设置抽帧的位置，但某些格式视频容易出现问题
            # if isinstance(video, str): video_cap.set(cv2.CAP_PROP_POS_FRAMES, count)
            # ret, frame = video_cap.read()
            if not ret or 0 < end < count or frame is None: break
            if size: frame = image_utils.resize_image(frame, size=size)
            if task: frame = task(frame, **kwargs)
            h, w = frame.shape[:2]
            if vis: image_utils.cv_show_image(kwargs.get("title", "video"), frame, delay=kwargs.get("delay", 10))
            if save_video:
                if not video_writer: video_writer = image_utils.get_video_writer(save_video, w, h, save_fps)
                video_writer.write(frame)
        count += 1
    cap.release()
    if video_writer:
        print("save video:{}".format(save_video))
        video_writer.release()


def video_iterator(video, save_video: str or int = None, interval=1, size=(), freq=0,
                   task: Callable = None, vis=False, **kwargs):
    """
    读取摄像头或者视频流迭代器
    Usage:
        from pybaseutils.cvutils import video_utils
        cap = video_utils.video_iterator(video, save_video, time=(4, 10))
        for data_info in cap:
            frame = data_info["frame"]
            ...
    :param video: String 视频文件，如*.avi,*.mp4,...
                       Int 摄像头ID，如0，1，2
    :param save_video: 保存task视频处理后的结果
    :param interval: 抽帧处理间隔，当interval=-1，表示当interval=fps,即一秒一帧
    :param size: 设置视频分辨率大小
    :param freq: 抽帧频率，当freq>0，表示interval=int(fps / freq)
    :param task: 回调函数： def task(frame, **kwargs)
    :param kwargs:回调函数输入参数,
                 delay: 控制显示延时,默认10S
                 title: 控制显示窗口名，默认video
                 clip_time: 开始播放时间time[0]，结束播放时间time[1]，单位秒S
                 clip_index: 开始播放位置clip[0]，结束播放位置clip[1]
                 speed: 保存视频的播放速度，默认是播放帧率
                 save_fps: 保存视频的帧率，默认是播放帧率
    :return: frame, count, w, h, fps =data_info['frame'],data_info['count'],data_info['w'],data_info['h'],data_info['fps']
             当输入是视频文件时，返回视频偏移量time和duration都是播放时间，单位S，差异不大
             当输入是摄像头时， 返回视频偏移量time是视频播放时间，duration是根据count计算的播放的时间
    """
    video = file_utils.str2number(video)
    if isinstance(video, str) and os.path.isfile(video):
        assert os.path.exists(video), f"video={video}"
    cap = image_utils.get_video_capture(video, fps=None)
    w, h, num_frames, fps = image_utils.get_video_info(cap, **kwargs)
    clip_time = kwargs.get("clip_time", tuple())  # TODO 开始播放时间time[0]，结束播放时间time[1]，单位秒S
    clip_index = kwargs.get("clip_index", tuple())  # TODO 开始播放位置clip[0]，结束播放位置clip[1]
    start, end = 0, -1
    if clip_time and fps > 0:
        start, end = int(clip_time[0] * fps), int(clip_time[1] * fps)
    elif clip_index:
        start, end = int(clip_index[0]), int(clip_index[1])
    end = min(end, num_frames) if end > 0 else num_frames  # TODO 当num_frames<0时，使用0<end<count继续播放
    interval = fps if interval == -1 else interval  # 当interval=-1，表示interval=fps,即一秒一帧
    interval = int(fps / freq) if freq > 0 else interval
    save_fps = max(kwargs.get("speed", 1) * fps // interval, 1)
    save_fps = kwargs.get("save_fps", save_fps)
    count = 0
    video_writer = None
    use_fast = kwargs.get("use_fast", False)
    data_info = {}
    t0 = -1
    while True:
        systime = timelib.time()
        ret, frame = (False, None) if use_fast else cap.read()  # 读取视频很快，但读取USB摄像头比较耗时
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000  # 获得视频偏移量毫秒为单位
        if t0 < 0 < t: t0 = t
        if t0 > 0: t = t - t0  # 获得视频偏移量毫秒为单位
        finish = 0 < end <= (count + interval)
        if count % interval == 0 and count >= start:
            # TODO 设置抽帧的位置，但某些格式视频容易出现问题
            if use_fast and isinstance(video, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, count)
                ret, frame = cap.read()
            if not ret or 0 < end <= count or frame is None: break
            if size: frame = image_utils.resize_image(frame, size=size)
            if task: frame = task(frame, **kwargs)
            h, w = frame.shape[:2]
            d = round(count / fps, 3)  # TODO 通过fps计算播放时间
            t = round(t, 3)  # 通过视频偏移量计算播放时间
            data_info = {"count": count, "time": t, "frame": frame, "w": w, "h": h, "fps": fps,
                         "finish": finish, 'duration': d, 'systime': systime}
            # TODO 返回data_info
            yield data_info
            frame = data_info["frame"]
            if vis: image_utils.cv_show_image(kwargs.get("title", "video"), frame, delay=kwargs.get("delay", 10))
            if save_video:
                h, w = frame.shape[:2]
                if not video_writer: video_writer = image_utils.get_video_writer(save_video, w, h, save_fps)
                video_writer.write(frame)
            if data_info['finish']: break  # 控制结束
        count += 1
    cap.release()
    if video_writer:
        print("save video:{}".format(save_video))
        video_writer.release()
    # yield data_info # TODO FIX 最后一帧数据重复返回


def resize_task(frame, **kwargs):
    frame = image_utils.resize_image(frame, size=(960, None))
    return frame


def rotation_task(frame, **kwargs):
    count = kwargs.get("count", 0)
    num = 200
    alpha = 0.1
    angle = [-i for i in range(num)][::-1] + [i for i in range(num)]
    angle = angle + angle[::-1]
    h, w = frame.shape[:2]
    frame = image_utils.image_rotation(frame, angle=alpha * angle[count % len(angle)])
    frame = image_utils.get_box_crop(frame, box=[0, 70, w, h - 70])
    return frame


def segment_video(video_file, save_file="", clip_time=(), clip_index=()):
    """
    分割视频
    :param video_file:  视频文件
    :param save_file:  输出分割视频文件
    :param clip_time:  分割视频时间, clip_time[0]开始时间，结束时间clip_time[1]，单位秒S
    :param clip_index: 分割视频索引, clip_index[0]开始位置，结束位置clip_index[1]
    :return:
    """
    if not save_file:
        name_id, postfix = file_utils.split_postfix(video_file)
        save_file = os.path.join(os.path.dirname(video_file), f"{name_id}_crop.mp4")
    os.makedirs(os.path.dirname(save_file), exist_ok=True)
    assert os.path.exists(video_file), f"输入视频文件不存在: {video_file}"
    cmd = ["ffmpeg", "-i", video_file]
    if clip_time and len(clip_time) == 2:
        start, end = clip_time
        # -ss 和 -to 放在 -i 之后实现精确解码切割（无 seek 误差）
        cmd.extend(["-ss", str(start), "-to", str(end)])
        # 若不需重新编码且可接受关键帧对齐，可启用下行加速：
        # cmd.extend(["-c", "copy"])
    elif clip_index and len(clip_index) == 2:
        c0, c1 = int(clip_index[0]), int(clip_index[1])
        # select 滤镜选择帧号范围内的帧，并重置时间戳
        vf_filter = f"select='between(n,{c0},{c1})',setpts=N/FRAME_RATE/TB"
        af_filter = f"aselect='between(n,{c0},{c1})',asetpts=N/SR/TB"
        cmd.extend(["-vf", vf_filter, "-af", af_filter, "-vsync", "vfr"])
    else:
        raise ValueError("必须提供 clip_time 或 clip_index 且参数为二元组")
    # 覆盖输出文件
    cmd.extend(["-y", save_file])
    # 执行命令
    try:
        print(" ".join(cmd))
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"视频分割完成: {save_file}")
    except subprocess.CalledProcessError as e:
        print(f"ffmpeg 执行失败:\n{e.stderr}")
        raise


if __name__ == "__main__":
    # video_file = "/home/dm/nasdata/release/CSDN/双目测距Demo视频(Python).MP4"
    # video_file = "/home/dm/视频/双目测距Demo视频(Python).mp4"
    # dst_file = "/home/dm/视频/双目测距Demo视频(Python)1.mp4"
    # video2frames(video_file, interval=10, vis=True)
    # frames2video(image_dir, interval=1, vis=True)
    # video2gif(video_file, interval=15, func=resize_task, fps=3, use_pil=False, vis=True)
    # video2video(video_file, dst_file, vis=True)
    video_file = "/home/PKing/Videos/人脸检测.mp4"
    frames = load_video(video_file, time=(0, 100), nums=-1, freq=2, size=(), use_rgb=False)
    times, index = get_video_sampling(freq=4, time=(0, 4), fps=20, random=False)
    print(times)
    print(index)
