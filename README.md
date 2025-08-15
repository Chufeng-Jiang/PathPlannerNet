## Setup + Starter Code

Using the [SuperTuxKart Drive Dataset](https://www.cs.utexas.edu/~bzhou/dl_class/drive_data.zip) to train the models. 

Download the dataset running the following command:
```bash
curl -s -L https://www.cs.utexas.edu/~bzhou/dl_class/drive_data.zip -o ./drive_data.zip && unzip -qo drive_data.zip
```

```
model/
drive_data/
```
## MLP Planner 

A MLP is implemented to learn how to drive!

Rather than learning from images directly, we will predict the desired trajectory of the vehicle from the ground truth lane boundaries.

After we have these the desired future trajectory (waypoints), we can use a simple controller to follow the waypoints and drive the vehicle in PySuperTuxKart.

To train this model, the following data is used:
* `track_left` - `(n_track, 2)` float, left lane boundaries points
* `track_right` - `(n_track, 2)` float, right lane boundaries points
* `waypoints` - `(n_waypoints, 2)` float, target waypoints
* `waypoints_mask` - `(n_waypoints,)` bool mask indicating "clean" waypoints

<img src="assets/sample.png" width="600">

For parts 1a/1b, the model will not use the image as input, and instead take in the ground truth `track_left` and `track_right` as input.

You can think of these two planners as having have perfect vision systems and knowledge of the world.

Relevant code:
* `datasets/road_dataset.py:RoadDataset.get_transform`
* `datasets/road_transforms.py:EgoTrackProcessor`

### Model

Implemented the `MLPPlanner` model in `models.py`.

The `forward` function receives a `(B, n_track, 2)` tensor of left lane boundaries and a `(B, n_track, 2)` tensor of right lane boundaries and should return a `(B, n_waypoints, 2)` tensor of predicted vehicle positions at the next `n_waypoints` time-steps.

For all parts in the model, the number of input boundary points `n_track=10` and the number of output waypoints `n_waypoints=3` are fixed.

My model has achieved:
- < 0.2 Longitudinal error
- < 0.6 Lateral error
- Longitudinal error (absolute difference in the forward direction) is a good proxy for how well the model can predict the speed of the vehicle, while lateral error (absolute difference in the left/right direction) is a good proxy for how well the model can predict the steering of the vehicle.

### Visualization

Once your model is able to predict the trajectory well, we can run the model in SuperTuxKart to see how well it drives!

To get SuperTuxKart and the visualization scripts running, 
```bash
pip install PySuperTuxKartData
pip install PySuperTuxKart --index-url=https://www.cs.utexas.edu/~bzhou/dl_class/pystk

# PySuperTuxKart requires several dependencies and has only been tested on certain systems.
# Check out https://www.cs.utexas.edu/~bzhou/dl_class/pystk/pysupertuxkart/
# for the full list of pre-built supported python versions / OS / CPU architectures.

# If this doesn't work, you can always run your model on Colab,
# or you can trying installing from source https://github.com/philkr/pystk
```

If you want to visualize the driving, see the following files in `supertux_utils` module:
* `evaluate.py` - logic on how the model's predictions are used to drive and how the game is run
* `visualizations.py` - matplotlib visualization of the driving (requires `imageio` to be installed)

Then you can run the following to see how your model drives:
```bash
python3 -m model.supertux_utils.evaluate --model mlp_planner --track lighthouse
```

See `model/supertux_utils/evaluate.py` for additional flags.

### Transformer Planner 

Another way to do this is by using a set of `n_waypoints` learned query embeddings to attend over the set of points in lane boundaries.

More specifically, the network will consist of cross attention using the waypoint embeddings as queries, and the lane boundary features as the keys and values.

This architecture most closely resembles the [Perceiver](https://arxiv.org/pdf/2103.03206) model, where in our setting, the "latent array" corresponds to the target waypoint query embeddings (`nn.Embedding`), while the "byte array" refers to the encoded input lane boundaries.

<img src="assets/perceiver_architecture.png" width="600">

My model has achieve:
- < 0.2 Longitudinal error
- < 0.6 Lateral error



## CNN Planner 

One major limitation of the previous models is that they require the ground truth lane boundaries as input.

In the previous models, we trained a model to predict these in image space, but reprojecting the lane boundaries from image space to the vehicle's coordinate frame is non-trivial as small depth errors are magnified through the re-projection process.

Rather than going through segmentation and depth estimation, we can learn to predict the lane boundaries in the vehicle's coordinate frame directly from the image!

Implemented the `CNNPlanner` model in `models.py`.

The `forward` function receives a `(B, 3, 96, 128)` image tensor as input and should return a `(B, n_waypoints, 2)` tensor of predicted vehicle positions at the next `n_waypoints` time-steps.

The previous models image backbones will be useful here, but you will need to modify the output layer to predict the desired waypoints.

My model has achieved:
- < 0.30 Longitudinal error
- < 0.45 Lateral error
