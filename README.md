# Reinforcement Learning in Trackmania
Developed by Austin Foltz & Brendt Kohl for MSCS 435: Advanced Machine Learning at The University of Wisconsin - Stout

# Introduction
One of the many topics we covered in MSCS 435 was reinforcement learning. On covering this topic, a video initially seen many years ago came to mind. This video involved the use of reinforcement learning to find the best possible route in a given trackmania track. On [rewatching this video](https://www.youtube.com/watch?v=Dw3BZ6O_8LY), inspiration for this project was born. 

### Trackmania
Trackmania (released in 2020), is a mostly free-to-play racing game that involves the player controlling a car to reach the end of the track as fast as possible. Trackmania has garnered several million players since its release, and is frequently used for reinforcement learning.

The end goal of this program has two objectives. First, the program should be able to finish the race track that it was given. Second, the program should be able to improve upon its previous times to minimize the time needed to finish the track. These goals, while intertwined, can be done largely independent of each other. While the car can reach the end of the track, it could do so in a very slow way, and while the car may not be able to reach the finish line, it can improve upon earlier segments to minimize the time spent on trying to complete them. Ideally, both of these could be worked on at the same time, but if needed, we could focus on one or the other and expect the model to still give visible progress.

### The Track
The track we used is from the Fall 2026 Campaign, specifically track 1. This track is among the easier tracks in this campaign, and thus is a prime track to train a model on.

![Top down view of the track](./img/track_image.png)

In this image, we can see the track we used to train the model. The starting point is shown on the left in green, and the end goal is on the bottom right of the track as a red circle.

The end goal, of course, is for the model to follow an optimal path shown below, or find one that's better. \
![Animation showing a path through the track](./img/trackmania-driving-line.gif)

### items used

[Openplanet](https://openplanet.dev/) is a script extender for Trackmania. It allows the use of plugins to be ran for various purposes. One of these, which we will exploit, is extracting data about the game. [Data Sender](https://openplanet.dev/plugin/datasender) is a plugin that allows the use of extracting various data from the game. A list of all data points that can be extracted is listed in [Datasent.txt](./dataSent.txt). From these, we only process or use the following:
| Data Point | Description |
|---|---|
| `available` | Whether the plugin is currently sending car data |
| `pos` (x, y, z) | The car's position in the world, used for reward gates, kill boxes and walls |
| `spd` | Car's overall speed (in m/s) |
| `frontSpeed` | Car's speed in the direction it is facing (m/s) |
| `sspd` / `vehicleState.velocity.sideSpeed` | Car's sideways (sliding) speed (m/s) |
| `accel` | How fast the car's speed is changing (m/s²) |
| `worldVel` (x, y, z) | Car's velocity in world coordinates |
| `dir` (x, y, z) | Unit vector for the direction the car is facing |
| `steer` | Steering input, -1 (left) to 1 (right) |
| `throttle` | Gas pedal input, 0 to 1 |
| `groundContact` | Whether any wheel is touching the ground |
| `finished` | Whether the car has crossed the finish line |
| `cp.localPlayer.isFinished` | Whether the player has finished the run (backup finish check) |
| `cp.localPlayer.cpCount` | Number of checkpoints passed this run |
| `cp.cpsToFinish` / `race.cpsToFinish` | Number of checkpoints needed to finish the track |
| `cp.localPlayer.cpTimes` | Race time when each checkpoint was reached |
| `cp.localPlayer.currentRaceTime` | Time since the race started (ms) |
| `cp.localPlayer.startTime` | Game time when the current race started, used to spot a restart |
| `cp.localPlayer.nbRespawnsRequested` | Number of respawns this run |
| `cp.localPlayer.spawnCount` | Spawn counter, used as a backup for the respawn count |

### Actions
The RL model can use a few actions to make its way through its environment.
- Throttle (0 to 1)
- Steering (-1 to 1)

Noticeably, our model can't brake, and so will have to slow down (if it needs to) by simply easing off the throttle.

# Methodology

## Training
The data extraced from the game via DataSender was used in a Proximal Policy Optimization (PPO) algorithm to assist in establishing the rewards and the penalties that the agent can receive. The training information is then stored as the agent attempts to complete the course, with the file containing the weights being able to be sent to other devices so the agent could run on other computers. 

The agent itself is a small actor-critic network. It uses a 21 value observation vector built from the game's data, which is passed through two ReLU layers of 256 units each. This is then split into two 'heads'. One head predicts the agent's actions, while the other estimates the value of its current state. The environment acts every 5 ms, so the agent takes 20 decisions every second. Each update to the PPO collects 2,048 steps, and computes averages with GAE. This then runs 10 epochs over minibatches of 64. In this update, we use a clip coefficient of 0.2, a value-loss weight of 0.5, a gradient-norm clipping at 0.5 and an entropy bonus of 0.01. We also use Adam with a learning rate of 3e-4. If we wanted to jump start training, we could also mimic TMRL's style of using a pre-recorded lap to know which way is 'forward'. These are recorded via [record_demonstration.py](./record_demonstration.py) and saved in [demonstrations](./demonstrations/).

## Methods

A large portion of our methodology involved letting the program train for a period of time, generally a few hours, and evaluating whether there are any problematic portions of the track, or if there were any weird behaviors the agent was doing that could be corrected. This was useful in determining such issues as the agent trying to reach an unreachable reward gate, or the agent being unable to climb an incline, but comes with a heavy downside with how long it would take to establish the pattern of issues that could point to a larger problem. Beyond just probable issues, the act of training the program in general took a long time, as we were essentially hand holding it to the finish line. However, to lighten the load somewhat, a secondary file was added to make sure that each new connection was working properly before we began the training and would be forced to learn about those issues after a period of hours.
If a problem area were to arise, say the car found a workaround for the implementation of the crash penalty, or started looping in circles to fake progress, then the first immediate step taken would be to apply a manual penalty whenever this problematic behavior occurred. If it continued to persist and only did so at a certain area of the track after a period, then a ‘kill box’ would be applied to that area to automatically establish a penalty whenever the car entered its given area. Should the issue not be able to be solved by penalties, then rewards were to be used. Lastly there are two established penalties specifically for actions that the agent takes, rather than events it experiences while going through the map. The first of these penalty triggers happen if the car is determined to have a speed of zero for a period of several seconds (idling), as this would either translate to the car being stuck or the agent not moving the car forward, both of which are problematic. The other action that always causes a penalty is backwards movement, which is the exact opposite of what we want to see on the map. Both of these penalties mean that the agent is penalized unless it chooses to keep moving forward.
At different segments along the racetrack, reward gates are manually placed. Due to how far apart the checkpoints were, it would be important to establish a more achievable goal for the agent to reach that it would be able to learn and improve upon. Each reward gate gives a fixed reward, with an added reward that slowly decreases the longer the gate goes without being passed through by the agent. This would incentives the agent to reach the gates as quickly as possible. Alongside the rewards established by the gate itself, there are rewards for every in game meter that the agent gets closer to the gate. Once the gate is passed, both the rewards it could receive from the gate and the rewards it gets from passing it are both removed, making the agent instead be funneled towards the next gate. This would repeat until the agent manages to reach the finish line of the track, where the map would reset. Otherwise, after a period of about 2000 actions on the part of the agent, the world would reset, with the progress it’s made saved to it’s datafile to be used for future references.

# Results
The model manages to go through the first ½ of the track on par with what is considered a “gold medal” run, otherwise considered one of the most challenging times in the game. It slows down after the halfway point, but recently is learning that hugging the right wall would enable it to get through a larger portion of the track and thus through more reward checkpoints than otherwise. We believe that if it trains for a longer time period, it will learn how to get through this section more consistently, then from there train on how to get through this section faster over time. Regardless of whether the agent manages to complete the course or not, it still has come a long way from the initial runs where it would slowly inch forward without making much progress in the course before crashing.
Something to note is how the program continues to ram into walls and hitboxes it has already far surpassed at most of its current runs. This leans into the need for it to focus more on the ‘exploitation’ part of ‘exploitation vs exploration.’ As it stands though, the exploration part will continue to be vital until it manages to finish the race a few times over, as without it achieving the overarching goal will continue to be a highly difficult endeavor to achieve.

# Reflection
The project, while enjoyable to work on, did have several issues that came up along it’s development, with more issues that are present with the current results. Firstly for the development stage researching a framework on how reinforcement algorithms could be implemented in Trackmania was a challenge, as almost all information found boiled down to the use of an external library's built in reinforcement algorithm, which if used would negate the purpose of this project. 
The biggest hurdle in this project is how long it takes to train the model. Training can take hours upon hours before getting a decent result, and changes to the algorithm or parameters forces us to restart training completely.

# Comparison to TMRL's built in trainer
We also used [TMRL](https://github.com/trackmania-rl/tmrl)'s built in LiDAR trainer to see how it may compare to our custom algorithm. This was simply ran through command line calls, so no files in the repository are related to it. Training was significantly faster using this method, and we reached a peak return around only a few hours into training. One caveat though, is that unlike the PPO model, this one seems to experience a gradual increase in progress and then just stops exploring. This can be seen in the metrics taken from training shown below for the first attempt.

![metrics for TMRL LiDAR attempt 1](./img/TMRL_LIDAR_3.png)

As you can see, it reached a peak, and then stopped exploring for some time before attempting to explore once again before just collapsing entirely. I think that this is partly due to the model taking too large of a step, which caused it to favor sitting still instead of driving forward. It could also be because a good run that ended in a crash would still result in a negative return, and so causing the critic to more favor the small penalties of sitting still and idling over exploring and getting a high penalty. To encourage exploration, and prevent idling, we ran it a second time with double the exploration (alpha) value, and a CONSTANT_PENALTY of -0.005. This resulted in a higher peak, and more gradual incline in learning, but still collapsed afterwards. To fully flesh out this problem would take more time than we are alotted for the project, but may be pursued afterwards individually simply for our satisfaction in finishing the project.

![metrics for TMRL LiDAR attempt 2](./img/TMRL_LIDAR_4.png)

# Related work
In a broader sense, reinforcement learning can be used for identification in images and videos, acting as a simplified form of visual comprehension. While it would require a large series of layers of reinforcement learning to identify items as we humans are capable of, should it be made with the goal of identifying specific targets, such as a tumor or abnormality in an X-ray, then it would be far more effective and useful. Reinforcement learning in a program like trackmania could be used as a jumping off point for more practical real world applications of a similar program. One of the biggest applications of using reinforcement learning in a racing game is its use in self driving cars. The LiDAR setup specifically is similar in nature to a self driving car and how it navigates.

# Future work
If we were to continue this work, we could choose to train the program on many of the different maps that the game has. This is a very basic way that we could continue this project, but it can be used as a way to get more practice in this field. Alternatively, the current means of training only works if the rewards and penalties are manually placed throughout the map. If we were to somehow implement a means of being able to train without requiring the tedious modifications to the game map that it has now, we would have an agent that would be able to solve a wider variety of maps while only training on one. A hypothetical implementation of this would be implementing a Lidar system that would allow the vehicle to “see” the walls of the map and upcoming turns. Similar to TMRL's LiDAR setup. Alongside this, it would need to have already been trained to know that collisions with walls would result in a penalty, and a way to distinguish between elevations in the track and walls. Problems with this would arise if the tracks we would try it on include jumps or have a crossroads of some sort, but as it stands now these are hypothetical problems in a hypothetical scenario.

# Citations

Bouteiller, Y., & Geze, E. (n.d.). *tmrl: Reinforcement learning for real-time applications* [Computer software]. GitHub. https://github.com/trackmania-rl/tmrl

Bouteiller, Y. (n.d.). *vgamepad: Virtual XBox360 and DualShock4 gamepads in Python* [Computer software]. GitHub. https://github.com/yannbouteiller/vgamepad

Nadeo. (2020). *Trackmania* [Video game]. Ubisoft.

Openplanet. (n.d.). *Openplanet* [Computer software]. https://openplanet.dev/

ar. (n.d.). *Data Sender* [Openplanet plugin]. Openplanet. https://openplanet.dev/plugin/datasender

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms*. arXiv. https://arxiv.org/abs/1707.06347

Towers, M., Kwiatkowski, A., Terry, J., et al. (2024). *Gymnasium: A standard interface for reinforcement learning environments*. arXiv. https://arxiv.org/abs/2407.17032

Yosh. (2023). *Training an unbeatable AI in Trackmania* [Video]. YouTube. https://www.youtube.com/watch?v=Dw3BZ6O_8LY