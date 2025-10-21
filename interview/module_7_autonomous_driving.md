# 模块7：自动驾驶算法

## 一、感知算法

### 1. 目标检测算法在自动驾驶中的应用

**答案：**

**1. 2D 目标检测（相机）：**

| 算法 | 骨干网络 | mAP | FPS | 适用场景 |
|------|---------|-----|-----|----------|
| YOLOv8 | CSPDarknet | 52.3% | 120 | 实时检测 |
| Faster R-CNN | ResNet-101 | 42.7% | 7 | 高精度 |
| DETR | ResNet-50 | 42.0% | 28 | 端到端 |
| YOLOv5-nano | MobileNet | 28.0% | 200 | 嵌入式 |

**YOLOv8 部署示例：**

```python
from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO("yolov8n.pt")

# 自动驾驶类别（COCO）
classes = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
    5: "bus", 7: "truck", 9: "traffic light", 11: "stop sign"
}

# 推理
results = model("road_scene.jpg", classes=list(classes.keys()))

# 后处理
for r in results:
    boxes = r.boxes
    for box in boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].cpu().numpy()
        
        if conf > 0.5:
            print(f"{classes[cls]}: {conf:.2f}, bbox: {xyxy}")
```

**2. 3D 目标检测（LiDAR + 相机）：**

**PointPillars（纯 LiDAR）：**

```python
import torch
import numpy as np

class PointPillarsDetector:
    def __init__(self):
        self.model = load_model("pointpillars.pth")
        
        # Pillar 配置
        self.x_range = (-50, 50)  # m
        self.y_range = (-50, 50)
        self.z_range = (-3, 1)
        self.pillar_size = 0.16  # m
        self.max_points_per_pillar = 32
    
    def preprocess(self, points):
        """
        points: [N, 4] (x, y, z, intensity)
        """
        # 1. 点云分组到 Pillar
        pillars = self.points_to_pillars(points)
        
        # 2. 提取 Pillar 特征
        pillar_features = self.pillar_feature_net(pillars)
        
        # 3. Scatter 到伪图像
        pseudo_image = self.scatter_to_bev(pillar_features)
        
        return pseudo_image
    
    def points_to_pillars(self, points):
        # 量化到 Pillar 坐标
        x_idx = ((points[:, 0] - self.x_range[0]) / self.pillar_size).astype(int)
        y_idx = ((points[:, 1] - self.y_range[0]) / self.pillar_size).astype(int)
        
        # 分组
        pillar_dict = {}
        for i, (x, y) in enumerate(zip(x_idx, y_idx)):
            key = (x, y)
            if key not in pillar_dict:
                pillar_dict[key] = []
            if len(pillar_dict[key]) < self.max_points_per_pillar:
                pillar_dict[key].append(points[i])
        
        return pillar_dict
    
    def detect(self, points):
        pseudo_image = self.preprocess(points)
        
        # 2D CNN 检测
        predictions = self.model(pseudo_image)
        
        # 后处理（NMS）
        boxes_3d = self.postprocess(predictions)
        
        return boxes_3d

# 使用
detector = PointPillarsDetector()
boxes = detector.detect(lidar_points)
# boxes: [N, 7] (x, y, z, l, w, h, yaw)
```

---

### 2. BEV 感知算法详解

**答案：**

**1. BEVFormer 架构：**

```python
import torch
import torch.nn as nn

class BEVFormer(nn.Module):
    def __init__(self):
        super().__init__()
        # 图像编码器
        self.img_backbone = ResNet50()
        self.img_neck = FPN()
        
        # BEV 查询
        self.bev_h = 200
        self.bev_w = 200
        self.bev_queries = nn.Embedding(self.bev_h * self.bev_w, 256)
        
        # Transformer
        self.spatial_cross_attn = SpatialCrossAttention(num_heads=8)
        self.temporal_self_attn = TemporalSelfAttention(num_heads=8)
        
        # 检测头
        self.detection_head = DetectionHead(num_classes=10)
    
    def forward(self, img_feats, prev_bev=None):
        """
        img_feats: [B, N_cams, C, H, W]
        """
        B, N, C, H, W = img_feats.shape
        
        # 1. 图像特征提取
        img_feats = self.img_backbone(img_feats.view(B*N, C, H, W))
        img_feats = self.img_neck(img_feats)
        img_feats = img_feats.view(B, N, -1, H//4, W//4)
        
        # 2. BEV queries
        bev_queries = self.bev_queries.weight.unsqueeze(0).repeat(B, 1, 1)
        # [B, 40000, 256]
        
        # 3. 空间交叉注意力（BEV <- Image）
        bev_feats = self.spatial_cross_attn(
            query=bev_queries,
            key=img_feats,
            value=img_feats,
            reference_points=self.get_ref_points()
        )
        
        # 4. 时序自注意力（融合历史帧）
        if prev_bev is not None:
            bev_feats = self.temporal_self_attn(
                query=bev_feats,
                key=torch.cat([bev_feats, prev_bev], dim=1),
                value=torch.cat([bev_feats, prev_bev], dim=1)
            )
        
        # 5. 检测
        detections = self.detection_head(bev_feats)
        
        return detections, bev_feats
    
    def get_ref_points(self):
        """生成 BEV 网格的 3D 参考点"""
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, self.bev_h - 0.5, self.bev_h),
            torch.linspace(0.5, self.bev_w - 0.5, self.bev_w)
        )
        
        # 转换到世界坐标（假设 BEV 范围 -50m ~ 50m）
        ref_x = (ref_x / self.bev_w - 0.5) * 100  # -50 ~ 50
        ref_y = (ref_y / self.bev_h - 0.5) * 100
        ref_z = torch.zeros_like(ref_x)
        
        ref_3d = torch.stack([ref_x, ref_y, ref_z], dim=-1)
        return ref_3d.flatten(0, 1)  # [40000, 3]

class SpatialCrossAttention(nn.Module):
    def __init__(self, num_heads=8, num_points=4, num_levels=4):
        super().__init__()
        self.num_heads = num_heads
        self.num_points = num_points
        self.num_levels = num_levels
        
        self.sampling_offsets = nn.Linear(256, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(256, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(256, 256)
        self.output_proj = nn.Linear(256, 256)
    
    def forward(self, query, key, value, reference_points):
        """
        query: [B, N_bev, C] - BEV queries
        value: [B, N_cams, C, H, W] - 图像特征
        reference_points: [N_bev, 3] - 3D 参考点
        """
        B, N_bev, C = query.shape
        B, N_cams, _, H, W = value.shape
        
        # 1. 生成采样偏移
        offsets = self.sampling_offsets(query)
        offsets = offsets.view(B, N_bev, self.num_heads, self.num_levels, self.num_points, 2)
        
        # 2. 计算注意力权重
        attn_weights = self.attention_weights(query)
        attn_weights = attn_weights.view(B, N_bev, self.num_heads, self.num_levels * self.num_points)
        attn_weights = torch.softmax(attn_weights, dim=-1)
        
        # 3. 将 3D 参考点投影到各相机平面
        ref_2d = self.project_to_cameras(reference_points)  # [N_bev, N_cams, 2]
        
        # 4. 加上偏移，得到采样点
        sampling_locations = ref_2d.unsqueeze(2).unsqueeze(3) + offsets
        # [B, N_bev, num_heads, num_cams, num_points, 2]
        
        # 5. 从图像特征中采样
        value_proj = self.value_proj(value.flatten(0, 1)).view(B, N_cams, H, W, C)
        sampled_feats = self.grid_sample(value_proj, sampling_locations)
        
        # 6. 加权聚合
        output = torch.sum(sampled_feats * attn_weights.unsqueeze(-1), dim=[2, 3, 4])
        output = self.output_proj(output)
        
        return output
```

**2. BEV 数据增强：**

```python
class BEVAugmentation:
    def __init__(self):
        self.flip_ratio = 0.5
        self.rotate_range = (-45, 45)
        self.scale_range = (0.9, 1.1)
    
    def __call__(self, images, boxes_3d, camera_params):
        # 1. 随机翻转
        if np.random.rand() < self.flip_ratio:
            images = [img.flip(-1) for img in images]  # 水平翻转
            boxes_3d[:, 1] *= -1  # y 坐标取反
            boxes_3d[:, 6] = -boxes_3d[:, 6]  # yaw 角取反
        
        # 2. 随机旋转
        angle = np.random.uniform(*self.rotate_range)
        rotation_matrix = self.get_rotation_matrix(angle)
        boxes_3d[:, :2] = boxes_3d[:, :2] @ rotation_matrix.T
        boxes_3d[:, 6] += np.deg2rad(angle)
        
        # 3. 随机缩放
        scale = np.random.uniform(*self.scale_range)
        boxes_3d[:, :3] *= scale
        boxes_3d[:, 3:6] *= scale
        
        return images, boxes_3d, camera_params
```

---

### 3. 多传感器融合策略

**答案：**

**1. TransFusion（Transformer 融合）：**

```python
class TransFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.camera_encoder = BEVEncoder()  # 相机 BEV
        self.lidar_encoder = PointPillars()  # LiDAR BEV
        
        self.fusion_transformer = nn.MultiheadAttention(
            embed_dim=256, num_heads=8
        )
        
        self.detection_head = DetectionHead()
    
    def forward(self, images, lidar_points, camera_params):
        # 1. 各自编码
        bev_cam = self.camera_encoder(images, camera_params)
        bev_lidar = self.lidar_encoder(lidar_points)
        # 两者都是 [B, C, H_bev, W_bev]
        
        # 2. 展平为序列
        B, C, H, W = bev_cam.shape
        bev_cam_seq = bev_cam.flatten(2).permute(2, 0, 1)  # [H*W, B, C]
        bev_lidar_seq = bev_lidar.flatten(2).permute(2, 0, 1)
        
        # 3. Transformer 交互
        fused_cam, _ = self.fusion_transformer(
            query=bev_cam_seq,
            key=bev_lidar_seq,
            value=bev_lidar_seq
        )
        
        fused_lidar, _ = self.fusion_transformer(
            query=bev_lidar_seq,
            key=bev_cam_seq,
            value=bev_cam_seq
        )
        
        # 4. 残差连接
        fused = fused_cam + fused_lidar + bev_cam_seq + bev_lidar_seq
        
        # 5. 重塑并检测
        fused = fused.permute(1, 2, 0).view(B, C, H, W)
        detections = self.detection_head(fused)
        
        return detections
```

**2. 传感器校准：**

```python
def calibrate_lidar_camera(lidar_points, camera_image, T_lidar_to_cam, K):
    """
    将 LiDAR 点投影到相机平面，用于可视化和融合
    
    lidar_points: [N, 3] (x, y, z) in LiDAR frame
    T_lidar_to_cam: [4, 4] 外参矩阵
    K: [3, 3] 相机内参
    """
    # 1. 转换到相机坐标系
    points_hom = np.hstack([lidar_points, np.ones((len(lidar_points), 1))])
    points_cam = (T_lidar_to_cam @ points_hom.T).T[:, :3]
    
    # 2. 过滤相机后方的点
    mask = points_cam[:, 2] > 0
    points_cam = points_cam[mask]
    
    # 3. 投影到图像平面
    points_2d = (K @ points_cam.T).T
    points_2d = points_2d[:, :2] / points_2d[:, 2:3]
    
    # 4. 过滤图像外的点
    h, w = camera_image.shape[:2]
    mask = (points_2d[:, 0] >= 0) & (points_2d[:, 0] < w) & \
           (points_2d[:, 1] >= 0) & (points_2d[:, 1] < h)
    
    return points_2d[mask], points_cam[mask, 2]  # 返回 2D 点和深度

# 可视化
def visualize_lidar_on_camera(image, points_2d, depths):
    import cv2
    
    # 根据深度上色
    depths_norm = (depths - depths.min()) / (depths.max() - depths.min())
    colors = cv2.applyColorMap((depths_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    
    for (x, y), color in zip(points_2d.astype(int), colors):
        cv2.circle(image, (x, y), 2, color.tolist(), -1)
    
    return image
```

---

## 二、轨迹预测

### 4. 轨迹预测算法（VectorNet、TNT）

**答案：**

**1. VectorNet（向量化场景表示）：**

```python
class VectorNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.polyline_encoder = PolylineEncoder()
        self.global_interaction = GlobalInteraction()
        self.decoder = TrajectoryDecoder()
    
    def forward(self, agent_polylines, map_polylines):
        """
        agent_polylines: 历史轨迹 [B, N_agents, T, 2]
        map_polylines: 地图元素（车道线等）[B, N_map, L, 2]
        """
        # 1. 编码 Polyline 为向量
        agent_feats = self.polyline_encoder(agent_polylines)  # [B, N_agents, C]
        map_feats = self.polyline_encoder(map_polylines)      # [B, N_map, C]
        
        # 2. 全局图交互
        all_feats = torch.cat([agent_feats, map_feats], dim=1)
        all_feats = self.global_interaction(all_feats)
        
        # 3. 解码未来轨迹
        agent_feats_updated = all_feats[:, :agent_feats.shape[1]]
        trajectories = self.decoder(agent_feats_updated)
        # [B, N_agents, K, T_future, 2]  K 个模式
        
        return trajectories

class PolylineEncoder(nn.Module):
    def forward(self, polylines):
        """
        polylines: [B, N, L, 2]  L 个点
        """
        # 向量化：相邻点的差分
        vectors = polylines[:, :, 1:] - polylines[:, :, :-1]  # [B, N, L-1, 2]
        
        # MLP 编码每个向量
        vector_feats = self.mlp(vectors)  # [B, N, L-1, C]
        
        # 聚合为 Polyline 特征
        polyline_feats = torch.max(vector_feats, dim=2)[0]  # [B, N, C]
        
        return polyline_feats
```

**2. TNT（Target-driven Network）：**

```python
class TNT(nn.Module):
    def __init__(self):
        super().__init__()
        self.target_generator = TargetGenerator()
        self.motion_estimator = MotionEstimator()
        self.scorer = Scorer()
    
    def forward(self, agent_history, map_info):
        # 1. 生成目标点候选
        target_candidates = self.target_generator(agent_history, map_info)
        # [B, K, 2]  K 个候选目标点
        
        # 2. 为每个目标生成轨迹
        trajectories = []
        for k in range(target_candidates.shape[1]):
            target = target_candidates[:, k]
            traj = self.motion_estimator(agent_history, target, map_info)
            trajectories.append(traj)
        
        trajectories = torch.stack(trajectories, dim=1)  # [B, K, T, 2]
        
        # 3. 评分（选择最可能的轨迹）
        scores = self.scorer(trajectories, agent_history, map_info)  # [B, K]
        
        return trajectories, scores

class TargetGenerator(nn.Module):
    def forward(self, agent_history, map_info):
        # 方法 1: 在车道中心线上采样
        lane_centerlines = map_info['lane_centerlines']
        targets = self.sample_on_lanes(lane_centerlines, num_samples=64)
        
        # 方法 2: 聚类历史终点
        # targets = self.cluster_endpoints(training_trajectories)
        
        return targets
```

**3. 评估指标：**

```python
def evaluate_trajectory_prediction(pred_trajs, gt_trajs):
    """
    pred_trajs: [B, K, T, 2]  K 个模式
    gt_trajs: [B, T, 2]
    """
    # 1. minADE (最小平均位移误差)
    ade = torch.norm(pred_trajs - gt_trajs.unsqueeze(1), dim=-1).mean(dim=-1)
    min_ade = ade.min(dim=1)[0].mean()
    
    # 2. minFDE (最小最终位移误差)
    fde = torch.norm(pred_trajs[:, :, -1] - gt_trajs[:, -1].unsqueeze(1), dim=-1)
    min_fde = fde.min(dim=1)[0].mean()
    
    # 3. Miss Rate (超过 2m 的比例)
    miss_threshold = 2.0
    min_fde_per_sample = fde.min(dim=1)[0]
    miss_rate = (min_fde_per_sample > miss_threshold).float().mean()
    
    return {
        'minADE': min_ade.item(),
        'minFDE': min_fde.item(),
        'MissRate': miss_rate.item()
    }
```

---

## 三、端到端自动驾驶

### 5. End-to-End 自动驾驶模型（UniAD）

**答案：**

**UniAD（Unified Autonomous Driving）架构：**

```python
class UniAD(nn.Module):
    def __init__(self):
        super().__init__()
        # 感知模块
        self.perception = BEVFormer()
        
        # 预测模块
        self.prediction = MotionFormer()
        
        # 规划模块
        self.planning = PlanningHead()
    
    def forward(self, images, camera_params, ego_history):
        # 1. 感知：检测 + 跟踪
        detections, tracks = self.perception(images, camera_params)
        # detections: [B, N_obj, 7] (x,y,z,l,w,h,yaw)
        # tracks: [B, N_obj, T_history, 7]
        
        # 2. 预测：轨迹预测
        predicted_trajs = self.prediction(tracks, map_info)
        # [B, N_obj, K_modes, T_future, 2]
        
        # 3. 规划：生成 ego 轨迹
        ego_trajectory = self.planning(
            detections=detections,
            predicted_trajs=predicted_trajs,
            ego_history=ego_history,
            goal=goal_point
        )
        # [T_future, 2]
        
        return {
            'detections': detections,
            'tracks': tracks,
            'predictions': predicted_trajs,
            'ego_plan': ego_trajectory
        }

class PlanningHead(nn.Module):
    def forward(self, detections, predicted_trajs, ego_history, goal):
        # 1. 编码场景上下文
        scene_context = self.encode_scene(detections, predicted_trajs)
        
        # 2. 编码自车状态
        ego_state = self.encode_ego(ego_history)
        
        # 3. 编码目标
        goal_feat = self.encode_goal(goal, ego_state)
        
        # 4. 查询解码
        ego_queries = self.ego_queries.weight.unsqueeze(0)  # [1, T_future, C]
        
        # Transformer 解码
        for layer in self.decoder_layers:
            ego_queries = layer(
                query=ego_queries,
                key=scene_context,
                value=scene_context
            )
        
        # 5. 预测控制序列
        ego_trajectory = self.output_head(ego_queries)
        # [B, T_future, 2] (x, y)
        
        return ego_trajectory
```

**损失函数设计：**

```python
def uniad_loss(predictions, targets):
    # 1. 感知损失
    det_loss = detection_loss(predictions['detections'], targets['det_labels'])
    track_loss = tracking_loss(predictions['tracks'], targets['track_ids'])
    
    # 2. 预测损失
    pred_loss = prediction_loss(
        predictions['predictions'],
        targets['future_trajs'],
        loss_type='min_ade'
    )
    
    # 3. 规划损失
    plan_loss = planning_loss(
        predictions['ego_plan'],
        targets['ego_future'],
        collision_map=targets['occupancy']
    )
    
    # 4. 加权求和
    total_loss = (
        1.0 * det_loss +
        0.5 * track_loss +
        2.0 * pred_loss +
        5.0 * plan_loss  # 规划最重要
    )
    
    return total_loss

def planning_loss(pred_traj, gt_traj, collision_map):
    # L2 损失
    l2_loss = F.mse_loss(pred_traj, gt_traj)
    
    # 碰撞损失（惩罚与障碍物重叠）
    collision_loss = 0
    for t in range(pred_traj.shape[1]):
        pos = pred_traj[:, t]  # [B, 2]
        # 检查是否在占用栅格内
        occupancy = sample_from_map(collision_map, pos)
        collision_loss += occupancy.mean()
    
    # 舒适性损失（限制加速度）
    accel = pred_traj[:, 2:] - 2*pred_traj[:, 1:-1] + pred_traj[:, :-2]
    comfort_loss = torch.norm(accel, dim=-1).mean()
    
    return l2_loss + 10.0 * collision_loss + 0.1 * comfort_loss
```

---

## 四、工程化实践

### 6. 自动驾驶系统的工程化挑战

**答案：**

**1. 数据闭环：**

```python
class DataEngine:
    def __init__(self):
        self.data_lake = DataLake()
        self.labeling_system = AutoLabeling()
        self.active_learning = ActiveLearning()
    
    def data_mining(self, logs):
        """从车队日志中挖掘 badcase"""
        badcases = []
        
        for log in logs:
            # 1. 检测失败（低置信度）
            if log['detection_confidence'] < 0.5:
                badcases.append(log)
            
            # 2. 预测误差大
            if log['prediction_error'] > 2.0:  # ADE > 2m
                badcases.append(log)
            
            # 3. 接管事件
            if log['disengagement']:
                badcases.append(log)
            
            # 4. Corner case 检测
            if self.is_corner_case(log):
                badcases.append(log)
        
        return badcases
    
    def is_corner_case(self, log):
        # 异常场景：雨天、夜间、罕见物体等
        if log['weather'] == 'heavy_rain':
            return True
        if log['time'] == 'night' and log['illumination'] < 10:
            return True
        if 'ambulance' in log['objects']:  # 救护车
            return True
        return False
    
    def auto_label(self, badcases):
        """自动标注"""
        labeled_data = []
        
        for case in badcases:
            # 方法 1: 多帧融合（利用时序信息）
            labels_multiframe = self.multiframe_labeling(case)
            
            # 方法 2: 多传感器融合（LiDAR 辅助标注相机）
            labels_multisensor = self.multisensor_labeling(case)
            
            # 方法 3: 预标注 + 人工审核
            labels_pre = self.model_pretrain_labeling(case)
            labels_final = self.human_review(labels_pre)
            
            labeled_data.append((case, labels_final))
        
        return labeled_data
    
    def retrain(self, labeled_data):
        """迭代训练"""
        # 加入新数据
        self.data_lake.add(labeled_data)
        
        # 重新训练
        train_data = self.data_lake.sample(strategy='balanced')
        model = train_model(train_data)
        
        # A/B 测试
        metrics = self.online_evaluation(model)
        
        if metrics['improvement'] > 0.05:
            self.deploy_model(model)
```

**2. 实时性保证：**

```python
class PerceptionPipeline:
    def __init__(self):
        self.max_latency = 100  # ms
        self.profiler = Profiler()
    
    def run(self, images, lidar_points):
        with self.profiler.profile('total'):
            # 1. 预处理（并行）
            with self.profiler.profile('preprocess'):
                img_tensor = self.preprocess_images(images)
                lidar_tensor = self.preprocess_lidar(lidar_points)
            
            # 2. 推理（异步）
            with self.profiler.profile('inference'):
                future_det = self.async_inference(img_tensor, 'detection')
                future_seg = self.async_inference(img_tensor, 'segmentation')
                future_3d = self.async_inference(lidar_tensor, '3d_detection')
            
            # 3. 后处理
            with self.profiler.profile('postprocess'):
                det_result = future_det.result()
                seg_result = future_seg.result()
                det_3d_result = future_3d.result()
                
                # NMS
                final_detections = self.nms(det_result, det_3d_result)
        
        # 4. 检查延迟
        latency = self.profiler.get_time('total')
        if latency > self.max_latency:
            print(f"警告: 延迟 {latency}ms > {self.max_latency}ms")
            # 降级策略：跳帧、降低分辨率等
        
        return final_detections
    
    def async_inference(self, data, model_name):
        """异步推理"""
        from concurrent.futures import ThreadPoolExecutor
        
        executor = ThreadPoolExecutor()
        future = executor.submit(self.models[model_name].predict, data)
        return future
```

**3. 长尾问题处理：**

```python
# Corner Case 分类
corner_cases = {
    'weather': ['heavy_rain', 'snow', 'fog'],
    'lighting': ['night', 'low_light', 'glare'],
    'objects': ['animals', 'debris', 'unusual_vehicles'],
    'road': ['construction', 'unmarked', 'damaged'],
    'behavior': ['aggressive_driver', 'jaywalking', 'wrong_way']
}

# 专门模型处理
class CornerCaseHandler:
    def __init__(self):
        self.specialized_models = {
            'night': NightVisionModel(),
            'rain': RainRemovalModel(),
            'small_objects': SmallObjectDetector()
        }
    
    def handle(self, scene_type, data):
        if scene_type in self.specialized_models:
            return self.specialized_models[scene_type](data)
        else:
            return self.default_model(data)
```

---

## 五、学习资源

### 推荐资料：
1. **论文**:
   - BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images
   - UniAD: Planning-oriented Autonomous Driving
   - VectorNet: Encoding HD Maps and Agent Dynamics
   
2. **数据集**:
   - nuScenes: 1000 scenes, 6 cameras + LiDAR
   - Waymo Open Dataset: 1000 segments, 5 cameras + 5 LiDARs
   - Argoverse 2: Motion forecasting

3. **开源项目**:
   - MMDetection3D: 3D 目标检测框架
   - OpenPCDet: 点云检测
   - Autoware: 开源自动驾驶系统

4. **课程**:
   - Toronto CSC2541: Visual Perception for Autonomous Driving
   - MIT 6.S094: Deep Learning for Self-Driving Cars

---

**下一步**: 最后学习模块 8（系统设计与项目经验），准备面试！
