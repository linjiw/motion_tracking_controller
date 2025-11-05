# Motion Tracking Controller - Technical Deep Dive

## Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Controller Design](#controller-design)
4. [Robot API Access](#robot-api-access)
5. [ONNX Model Integration](#onnx-model-integration)
6. [Observation System](#observation-system)
7. [Command System](#command-system)
8. [Coordinate Frame Transformations](#coordinate-frame-transformations)
9. [Configuration and Parameters](#configuration-and-parameters)
10. [Data Flow](#data-flow)

---

## Overview

The **Motion Tracking Controller** is a C++ implementation for executing learned motion tracking policies on legged robots. It's built on top of the [legged_control2](https://qiayuanl.github.io/legged_control2_doc/) framework and serves as both a functional controller for the BeyondMimic project and an example of how to implement custom RL-based controllers.

**Key Features:**
- Real-time inference using ONNX Runtime (CPU)
- Integration with ROS 2 (Humble)
- Support for both simulation (MuJoCo) and real robot hardware
- Reference motion tracking for whole-body control
- Modular observation and command management

---

## Architecture

### High-Level Component Hierarchy

```
┌──────────────────────────────────────┐
│  ROS 2 Controller Manager            │
│  (ros2_control framework)            │
└──────────────┬───────────────────────┘
               │
               ▼
┌──────────────────────────────────────┐
│  MotionTrackingController            │
│  (Inherits from RlController)        │
├──────────────────────────────────────┤
│  - Manages lifecycle (init/config)   │
│  - Registers observations            │
│  - Registers commands                │
└───┬────────────────────┬─────────────┘
    │                    │
    ▼                    ▼
┌─────────────────┐  ┌──────────────────┐
│ ObservationMgr  │  │  CommandManager  │
│                 │  │                  │
│ - Motion terms  │  │ - MotionCommand  │
│ - Base terms    │  │ - Policy output  │
└─────────────────┘  └────────┬─────────┘
                              │
                              ▼
                     ┌──────────────────┐
                     │ MotionOnnxPolicy │
                     │                  │
                     │ - ONNX Runtime   │
                     │ - Neural network │
                     └──────────────────┘
```

### Core Components

| Component | File | Purpose |
|-----------|------|---------|
| **MotionTrackingController** | `MotionTrackingController.{h,cpp}` | Main controller class that orchestrates all components |
| **MotionOnnxPolicy** | `MotionOnnxPolicy.{h,cpp}` | Wraps ONNX model, handles inference and reference motion extraction |
| **MotionCommandTerm** | `MotionCommand.{h,cpp}` | Provides reference joint positions/velocities from policy |
| **MotionObservation** | `MotionObservation.h` | Defines observation terms for the policy network |

---

## Controller Design

### Inheritance Chain

```
controller_interface::ControllerInterface  (ROS 2 ros2_control)
    ↑
legged::RlController  (from legged_rl_controllers)
    ↑
legged::MotionTrackingController  (this package)
```

### Lifecycle Management

The controller follows the ROS 2 lifecycle node pattern:

#### 1. `on_init()` (MotionTrackingController.cpp:7-19)
- Calls parent `RlController::on_init()`
- Declares ROS parameters:
  - `motion.start_step`: Starting timestep for motion playback (default: 0)

#### 2. `on_configure()` (MotionTrackingController.cpp:22-34)
- Loads ONNX model from path specified in `policy.path` parameter
- Creates `MotionOnnxPolicy` instance with start step
- Initializes policy (loads model, parses metadata)
- Extracts configuration from model metadata:
  - Anchor body name
  - List of tracked body names
- Calls parent `RlController::on_configure()`

#### 3. `on_activate()` (MotionTrackingController.cpp:37-42)
- Activates the controller
- Calls parent activation which starts the control loop

#### 4. `on_deactivate()` (MotionTrackingController.cpp:45-50)
- Deactivates the controller
- Stops control loop

### Command and Observation Registration

The controller uses a plugin-style system to register custom terms:

#### `parserCommand()` (MotionTrackingController.cpp:53-63)
- Called by the framework to register command terms
- Checks if name is "motion"
- Creates and registers `MotionCommandTerm` with the command manager
- Falls back to parent class for standard commands

#### `parserObservation()` (MotionTrackingController.cpp:65-81)
- Called by the framework to register observation terms
- Supports multiple observation types:
  - `motion_ref_pos_b` / `motion_anchor_pos_b`: Reference anchor position (3D)
  - `motion_ref_ori_b` / `motion_anchor_ori_b`: Reference anchor orientation (6D rotation matrix)
  - `robot_body_pos`: Current robot body positions (3D × N bodies)
  - `robot_body_ori`: Current robot body orientations (6D × N bodies)
- Falls back to parent class for standard observations (e.g., joint states)

---

## Robot API Access

The controller accesses robot state and kinematics through the **legged_control2** framework, which provides abstractions over ROS 2's ros2_control and the Pinocchio rigid body dynamics library.

### Available Robot APIs

#### From `RlController` Base Class:

The `RlController` provides access to:

```cpp
// Robot model (Pinocchio-based)
model_  // SharedPtr to legged::Model

// Managers
commandManager_      // Manages all command terms
observationManager_  // Manages all observation terms
policy_              // The neural network policy
```

#### Accessing Robot State via Pinocchio

The framework uses [Pinocchio](https://github.com/stack-of-tasks/pinocchio) for kinematics:

```cpp
// Get Pinocchio model (contains robot structure)
const auto& pinModel = model_->getPinModel();

// Get Pinocchio data (contains computed kinematics)
const auto& pinData = model_->getPinData();
```

**Key Pinocchio Data Structures:**

| Field | Type | Description |
|-------|------|-------------|
| `pinModel.nframes` | `int` | Number of frames in the model |
| `pinModel.getFrameId(name)` | `FrameIndex` | Get frame ID by name |
| `pinData.oMf[frameId]` | `pinocchio::SE3` | Transform from world to frame |
| `pinData.oMf[i].translation()` | `Eigen::Vector3d` | Position of frame i |
| `pinData.oMf[i].rotation()` | `Eigen::Matrix3d` | Orientation of frame i |

#### Example: Getting Body Position (MotionCommand.cpp:66-74)

```cpp
vector_t MotionCommandTerm::getRobotBodyPositionLocal() const {
  const auto& data = model_->getPinData();
  const auto& anchorPoseReal = data.oMf[anchorRobotIndex_];
  vector_t value(3 * cfg_.bodyNames.size());

  for (size_t i = 0; i < cfg_.bodyNames.size(); ++i) {
    // Get body pose in world frame
    const auto& bodyPoseWorld = data.oMf[bodyIndices_[i]];
    // Transform to anchor's local frame
    const auto& bodyPoseLocal = anchorPoseReal.actInv(bodyPoseWorld);
    value.segment(3 * i, 3) = bodyPoseLocal.translation();
  }
  return value;
}
```

### Valid APIs Summary

| API Category | How to Access | Example Usage |
|--------------|---------------|---------------|
| **Frame transforms** | `model_->getPinData().oMf[frameId]` | Get position/orientation of any body |
| **Frame lookup** | `model_->getPinModel().getFrameId(name)` | Convert frame name to index |
| **Joint states** | Provided by base class observations | Accessed via observation terms |
| **Model info** | `model_->getPinModel()` | Get number of joints, frames, etc. |
| **Forward kinematics** | Automatically updated in `getPinData()` | Results available in `oMf` array |

---

## ONNX Model Integration

### MotionOnnxPolicy Class

Inherits from `OnnxPolicy` (legged_rl_controllers) and extends it for motion tracking.

#### Model Metadata (MotionOnnxPolicy.cpp:43-49)

The ONNX model stores configuration in its metadata:

```cpp
void MotionOnnxPolicy::parseMetadata() {
  OnnxPolicy::parseMetadata();
  anchorBodyName_ = getMetadataStr("anchor_body_name");  // e.g., "pelvis"
  bodyNames_ = parseCsv<std::string>(getMetadataStr("body_names"));
  // e.g., ["LL_FOOT", "LR_FOOT", "left_hand", "right_hand"]
}
```

**Required Metadata Fields:**
- `anchor_body_name`: Reference frame for motion (usually pelvis/torso)
- `body_names`: Comma-separated list of tracked body parts
- (Inherited) `observation_names`, `action_names`, etc.

#### Model Inference (MotionOnnxPolicy.cpp:17-41)

The `forward()` function runs one inference step:

**Inputs:**
```cpp
// 1. Observations (from robot)
observations  // vector_t: current robot state

// 2. Time step (for motion sequence playback)
timeStep_(0, 0) = timeStep_++;  // Auto-increments each call
```

**Outputs:**
```cpp
// Extracted from ONNX output tensors:
jointPosition_      // Target joint positions
jointVelocity_      // Target joint velocities
bodyPositions_      // Reference body positions (world frame)
bodyOrientations_   // Reference body orientations (quaternions)
```

**ONNX Tensor Names (hardcoded):**
- Input: `"time_step"`
- Outputs: `"joint_pos"`, `"joint_vel"`, `"body_pos_w"`, `"body_quat_w"`

#### Reset Behavior (MotionOnnxPolicy.cpp:11-15)

```cpp
void MotionOnnxPolicy::reset() {
  OnnxPolicy::reset();  // Reset hidden states if any
  timeStep_ = startStep_;  // Jump to configured start frame
  forward(vector_t::Zero(getObservationSize()));  // Warm-up inference
}
```

This allows starting motion playback from a specific frame (useful for skipping initial idle frames).

### Model Export Requirements

Models must be exported with the specific tensor names and metadata expected by this controller. See the [exporter script](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/utils/exporter.py) for the correct format.

---

## Observation System

Observations are the inputs to the neural network policy. They describe the current state of the robot and the reference motion.

### Observation Architecture

```
ObservationManager
    │
    ├─ Standard Observations (from RlController)
    │   ├─ joint_pos
    │   ├─ joint_vel
    │   ├─ base_ang_vel
    │   └─ ...
    │
    └─ Motion-Specific Observations
        ├─ motion_anchor_pos_b (MotionAnchorPosition)
        ├─ motion_anchor_ori_b (MotionAnchorOrientation)
        ├─ robot_body_pos (RobotBodyPosition)
        └─ robot_body_ori (RobotBodyOrientation)
```

### Custom Observation Terms

All motion observations inherit from `MotionObservation` which holds a reference to `MotionCommandTerm`.

#### 1. MotionAnchorPosition (MotionObservation.h:22-29)

**Purpose:** Provides the reference anchor position in the robot's current anchor frame.

**Size:** 3 (x, y, z)

**Calculation:** (MotionCommand.cpp:49-55)
```cpp
vector3_t MotionCommandTerm::getAnchorPositionLocal() const {
  const auto& anchorPoseReal = model_->getPinData().oMf[anchorRobotIndex_];
  const auto& anchorPos = motionPolicy_->getBodyPositions()[anchorMotionIndex_];

  // Transform reference position from world to robot's anchor frame
  return anchorPoseReal.actInv(worldToInit_.act(anchorPos));
}
```

**Interpretation:** Where the reference motion's anchor point should be, relative to current anchor.

#### 2. MotionAnchorOrientation (MotionObservation.h:31-38)

**Purpose:** Provides the reference anchor orientation in the robot's current anchor frame.

**Size:** 6 (first two columns of rotation matrix: R[:,0:2].flatten())

**Calculation:** (MotionCommand.cpp:57-64)
```cpp
vector_t MotionCommandTerm::getAnchorOrientationLocal() const {
  const auto& anchorPoseReal = model_->getPinData().oMf[anchorRobotIndex_];
  const pinocchio::SE3 anchorOri(motionPolicy_->getBodyOrientations()[anchorMotionIndex_],
                                  vector3_t::Zero());

  // Transform reference orientation to robot's anchor frame
  const auto rot = anchorPoseReal.actInv(worldToInit_.act(anchorOri)).rotation();

  // Encode as 6D representation (continuous representation)
  vector_t rot6(6);
  rot6 << rot(0,0), rot(0,1), rot(1,0), rot(1,1), rot(2,0), rot(2,1);
  return rot6;
}
```

**Why 6D?** This is a continuous representation of rotation (Zhou et al., "On the Continuity of Rotation Representations in Neural Networks"). More stable for neural networks than quaternions or Euler angles.

#### 3. RobotBodyPosition (MotionObservation.h:40-47)

**Purpose:** Provides current positions of all tracked bodies relative to the anchor.

**Size:** 3 × N bodies

**Calculation:** (MotionCommand.cpp:66-74)
```cpp
vector_t MotionCommandTerm::getRobotBodyPositionLocal() const {
  const auto& anchorPoseReal = model_->getPinData().oMf[anchorRobotIndex_];
  vector_t value(3 * cfg_.bodyNames.size());

  for (size_t i = 0; i < cfg_.bodyNames.size(); ++i) {
    const auto& bodyPoseLocal = anchorPoseReal.actInv(
        model_->getPinData().oMf[bodyIndices_[i]]);
    value.segment(3 * i, 3) = bodyPoseLocal.translation();
  }
  return value;
}
```

**Interpretation:** Current body positions in anchor's frame. Used by policy to compare with reference.

#### 4. RobotBodyOrientation (MotionObservation.h:49-56)

**Purpose:** Provides current orientations of all tracked bodies relative to the anchor.

**Size:** 6 × N bodies

**Calculation:** (MotionCommand.cpp:77-88)
```cpp
vector_t MotionCommandTerm::getRobotBodyOrientationLocal() const {
  const auto& anchorPoseReal = model_->getPinData().oMf[anchorRobotIndex_];
  vector_t value(6 * cfg_.bodyNames.size());

  for (size_t i = 0; i < cfg_.bodyNames.size(); ++i) {
    const auto& rot = anchorPoseReal.actInv(
        model_->getPinData().oMf[bodyIndices_[i]]).rotation();
    vector_t rot6(6);
    rot6 << rot(0,0), rot(0,1), rot(1,0), rot(1,1), rot(2,0), rot(2,1);
    value.segment(i * 6, 6) = rot6;
  }
  return value;
}
```

**Interpretation:** Current body orientations in 6D representation. Policy compares with reference.

---

## Command System

Commands are the outputs of the controller that get sent to the robot's actuators.

### MotionCommandTerm

The `MotionCommandTerm` (MotionCommand.h) bridges the policy output to the robot command interface.

#### Initialization (MotionCommand.cpp:13-47)

The `reset()` function is called when the controller activates:

```cpp
void MotionCommandTerm::reset() {
  // 1. Look up frame indices
  const auto& pinModel = model_->getPinModel();
  anchorRobotIndex_ = pinModel.getFrameId(cfg_.anchorBody);

  for (const auto& bodyName : cfg_.bodyNames) {
    bodyIndices_.push_back(pinModel.getFrameId(bodyName));
  }

  // 2. Find anchor body in motion data
  for (size_t i = 0; i < cfg_.bodyNames.size(); ++i) {
    if (cfg_.bodyNames[i] == cfg_.anchorBody) {
      anchorMotionIndex_ = i;
      break;
    }
  }

  // 3. Align motion to current robot pose (position + yaw only)
  pinocchio::SE3 initToAnchor(...);  // First frame of motion
  pinocchio::SE3 worldToAnchor = model_->getPinData().oMf[anchorRobotIndex_];

  // Remove pitch/roll, keep only yaw
  initToAnchor.rotation() = yawQuaternion(quaternion_t(initToAnchor.rotation()));
  worldToAnchor.rotation() = yawQuaternion(quaternion_t(worldToAnchor.rotation()));

  // Compute alignment transform
  worldToInit_ = worldToAnchor * initToAnchor.inverse();
}
```

**Key Insight:** The motion is aligned to the robot's current position and yaw at activation. This allows the robot to start the motion from any initial pose.

#### Command Output (MotionCommand.cpp:9-11)

```cpp
vector_t MotionCommandTerm::getValue() {
  return (vector_t(getSize()) <<
          motionPolicy_->getJointPosition(),
          motionPolicy_->getJointVelocity()).finished();
}
```

**Output Format:** `[q_des[0], ..., q_des[N], qd_des[0], ..., qd_des[N]]`

This provides reference joint positions and velocities to the low-level controller (e.g., PD controller).

---

## Coordinate Frame Transformations

Understanding the frame transformations is crucial for understanding how the motion reference is aligned and transformed.

### Key Frames

```
world (W)
  │
  ├─ anchor_robot (current robot anchor frame)
  │
  └─ motion_init (aligned motion coordinate system)
      │
      └─ anchor_motion (reference motion anchor frame)
```

### Transformation Chain

#### 1. Motion Initialization (MotionCommand.cpp:36-42)

When the controller activates, it computes `worldToInit_`:

```
worldToInit_ = T_W_to_anchor_robot * T_anchor_motion_to_motion_init

Where:
- T_W_to_anchor_robot: Current robot anchor pose (position + yaw only)
- T_anchor_motion_to_motion_init: Inverse of first motion frame (position + yaw only)
```

**Effect:** The motion's coordinate system is translated and rotated (yaw only) to match the robot's current pose.

#### 2. Anchor Position Transformation (MotionCommand.cpp:49-55)

```
p_anchor_local = T_anchor_robot_inv * (T_world_to_init * p_anchor_motion)

Where:
- p_anchor_motion: Reference anchor position from ONNX (in motion frame)
- T_world_to_init: Alignment transform computed at initialization
- T_anchor_robot_inv: Inverse of current robot anchor pose
```

**Result:** Reference position in robot's current anchor frame.

#### 3. Rotation Representation

Rotations are converted to **6D representation** (first two columns of rotation matrix):

```cpp
// From 3x3 rotation matrix R:
rot6 = [R(0,0), R(0,1), R(1,0), R(1,1), R(2,0), R(2,1)]
```

This encoding is continuous and avoids singularities, making it suitable for neural network inputs.

### Utility Functions

#### `rotationToVectorWxyz()` (common.h:18-27)

Converts rotation to quaternion in `[w, x, y, z]` order (Pinocchio uses `[x, y, z, w]`).

#### `yawQuaternion()` (MotionCommand.h:44-49)

Extracts only the yaw component of a rotation, zeroing pitch and roll:

```cpp
template <typename Scalar>
Eigen::Quaternion<Scalar> yawQuaternion(const Eigen::Quaternion<Scalar>& q) {
  Scalar yaw = std::atan2(2*(q.w()*q.z() + q.x()*q.y()),
                          1 - 2*(q.y()*q.y() + q.z()*q.z()));
  return Eigen::Quaternion<Scalar>(cos(yaw/2), 0, 0, sin(yaw/2));
}
```

---

## Configuration and Parameters

### ROS Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `policy.path` | string | (required) | Path to ONNX model file |
| `motion.start_step` | int | 0 | Starting frame for motion playback |

#### Launch File Configuration (mujoco.launch.py:84-92)

Parameters can be set via launch arguments:

```bash
ros2 launch motion_tracking_controller mujoco.launch.py \
    policy_path:=/path/to/model.onnx \
    start_step:=50
```

### Controller Configuration (controllers.yaml)

Located at `config/g1/controllers.yaml`:

```yaml
controller_manager:
  ros__parameters:
    update_rate: 500  # Control frequency in Hz
    walking_controller:
      type: motion_tracking_controller/MotionTrackingController

walking_controller:
  ros__parameters:
    # Policy parameters set dynamically by launch file
    # Additional parameters would go here
```

### Model Metadata Configuration

The ONNX model itself contains critical configuration:

```python
# In the training/export code:
metadata = {
    "anchor_body_name": "pelvis",
    "body_names": "LL_FOOT,LR_FOOT,left_hand,right_hand",
    # ... other metadata
}
```

This metadata is parsed in `MotionOnnxPolicy::parseMetadata()`.

---

## Data Flow

### Complete Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│ 1. PERCEPTION                                                │
│    - Joint encoder readings                                  │
│    - IMU data (orientation, angular velocity)               │
│    - Contact sensors (optional)                             │
└────────────────┬────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. STATE ESTIMATION (StateEstimator controller)             │
│    - Sensor fusion                                           │
│    - Base pose estimation                                    │
│    - Provides robot_description transforms                  │
└────────────────┬────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. FORWARD KINEMATICS (Pinocchio)                           │
│    - Updates model_->getPinData().oMf[i] for all frames    │
└────────────────┬────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. OBSERVATION COLLECTION                                    │
│    MotionCommandTerm:                                        │
│    - Calls policy_->forward() with current observations    │
│    - Gets reference motion from ONNX model                  │
│                                                              │
│    ObservationManager:                                       │
│    - Collects all observation terms:                        │
│      * Joint positions/velocities (from hardware interface) │
│      * Base angular velocity (from IMU)                     │
│      * Motion anchor position (from MotionCommandTerm)      │
│      * Motion anchor orientation (from MotionCommandTerm)   │
│      * Robot body positions (from Pinocchio)                │
│      * Robot body orientations (from Pinocchio)             │
│    - Concatenates into single observation vector            │
└────────────────┬────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. POLICY INFERENCE (MotionOnnxPolicy)                      │
│    Inputs:                                                   │
│    - observations: [N_obs] vector from ObservationManager   │
│    - time_step: current motion frame index                  │
│                                                              │
│    ONNX Runtime Inference                                    │
│                                                              │
│    Outputs:                                                  │
│    - joint_pos: [N_joints] reference positions              │
│    - joint_vel: [N_joints] reference velocities             │
│    - body_pos_w: [N_bodies, 3] reference body positions     │
│    - body_quat_w: [N_bodies, 4] reference orientations      │
└────────────────┬────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. COMMAND GENERATION (MotionCommandTerm)                   │
│    - Returns [q_ref, qd_ref] from policy                    │
│    - Stored reference body poses for next observation cycle │
└────────────────┬────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│ 7. LOW-LEVEL CONTROL (Hardware Interface)                   │
│    - PD control: τ = Kp*(q_ref - q) + Kd*(qd_ref - qd)     │
│    - Sends torque commands to actuators                     │
└─────────────────────────────────────────────────────────────┘
```

### Timing

At **500 Hz** (default update rate):
- Every 2ms, the controller:
  1. Reads sensor data
  2. Computes forward kinematics
  3. Collects observations
  4. Runs ONNX inference (policy forward pass)
  5. Extracts reference motion
  6. Sends commands to actuators

### Circular Dependency Handling

**Challenge:** Observations need reference motion, but policy needs observations.

**Solution:**
1. **First call** (in reset): Run policy with zero observations to get initial reference
2. **Subsequent calls**: Use reference from previous timestep in current observations

```cpp
// In MotionOnnxPolicy::reset()
forward(vector_t::Zero(getObservationSize()));  // Initialize reference

// In control loop:
// - Observations use reference from timestep T-1
// - Policy produces reference for timestep T
// - Reference T stored for next cycle
```

---

## Summary

### Key Takeaways

1. **Modular Design**: Controller, policy, commands, and observations are cleanly separated.

2. **Framework Integration**: Built on legged_control2, leveraging ROS 2 and Pinocchio for robot control and kinematics.

3. **ONNX Runtime**: Uses CPU inference for portability; model stores all configuration in metadata.

4. **Reference Tracking**: Policy outputs reference motion (joint positions/velocities, body poses) that the robot tracks.

5. **Frame Transformations**: Careful handling of coordinate frames ensures motion aligns with robot's initial pose.

6. **Observation Space**: Combines robot state (joint angles, IMU) with motion reference (anchor pose) and body tracking (positions/orientations).

### Extending This Controller

To customize for your own robot or motion policy:

1. **Change Robot**: Update `config/<robot>/controllers.yaml` with your joint names and parameters
2. **Change Observations**: Add new `ObservationTerm` classes in `MotionObservation.h`
3. **Change Commands**: Modify `MotionCommandTerm` or create new `CommandTerm` subclasses
4. **Change Model**: Export new ONNX model with required metadata and tensor names

### Further Reading

- [legged_control2 Documentation](https://qiayuanl.github.io/legged_control2_doc/)
- [Pinocchio Documentation](https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/master/doxygen-html/)
- [BeyondMimic Paper](https://arxiv.org/abs/2508.08241)
- [Training Code (whole_body_tracking)](https://github.com/HybridRobotics/whole_body_tracking)
