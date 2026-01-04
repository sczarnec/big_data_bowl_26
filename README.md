Big Data Bowl 26 README
================
2026-01-04

# TCN for Player Movement Predictions

This was a really fun project. The task for the NFL Big Data Bowl 2026
was to predict player movement. X and Y coordinates (along with some
physics variables like speed, acceleration, heading, direction) were
given to us from the time of the snap until the time the pass was thrown
at a tenth of a second level for passing plays. The goal was to
predict 1) targeted receiver and 2) defenders in coverage movement from
the time the ball was thrown until it landed (complete or incomplete).
The evaluation criteria was RMSE that took into account both X and Y at
each timestep. For more information on the actual competition, go to
this link:
<https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/data>

Final test results were computed on real games that occured after the
submission deadline. We had an idea of how we would do but did not know
for sure. We did not win, but we had a strong model. Our final test
score was an RMSE of .705 with the winner finishing with .504. This was
a sick geospatial project though, and I look forward to entering in more
in the future. Here are notes on the architecture and our learnings
about movement predictions.

As a guide for this README, I’d say to read the “Our Strategy” and
“Biggest Problems…” sections because those are the overall approaches
and really cool learnings I want to ponder some more. Past that, it gets
into the architecture and feature engineering weeds, so proceed with
caution.

<br>

## Our Strategy

I teamed up with my friend to come up with a solution for this project.
On my end, I created a Temporal Convolutional Network for prediction.
TCNs operate as CNNs that are modified for time series data
(<https://www.sciencedirect.com/topics/computer-science/temporal-convolutional-network>).
Instead of taking in 3D data like computer vision CNNs do, these take in
one dimensional time series data. Using this, they convolve across time
steps to encode relationships between these time steps within the same
node. As for their input channels in our case, instead of the typical 3
channels of RGB or 1 channel for greyscale, these TCNs take in different
input features as channels. For example, Xs are one channel, Ys are one
channel, Speed is one channel, etc. Since we have data at each time step
for most variables, this is how they were encoded. These are cited in
many financial market prediction papers as a successful architecture
(<https://www.sciencedirect.com/science/article/pii/S2590005625000013>)

For static variables that don’t change over time (e.g. yardline, player
position, etc.), there were two options. For the static numerics, most
were just passed in as a TCN channel. Their value just stayed the same
over time. After testing, it was determined that this was the best
method to include them (as opposed to late fusion). For static
categoricals (like position), we could not pass them in this way. So
instead, we added a static encoder for these. Embeddings were created
and modified through backpropogation. They are fused/concatenated to the
final layer of the TCN right before a final MLP head.

<img src="overall_architecture.png" alt="" width="100%" style="display: block; margin: auto;" />

As you can see, there are 6 temporal blocks in this architecture. Inside
each are 2 convolutional networks. After each one is chomp padding to
handle the fact that we are predicting different numbers of timesteps
(e.g. makes sure we only include 15 predictions if there are 15 labels
to predict.) Then there is Batch Normalization for regularization,
followed by ReLU activation, and Dropout for more regularization
(testing showed including both led to better validation results.) A
residual path was added for more stable training before a final ReLU
activation.

<img src="temporal_block.png" alt="" width="20%" style="display: block; margin: auto;" />

<br>

## Biggest Problems that could Improve the Model if Solved

A lot of this project was coming up with cool features and tuning the
architecture to get better. A lot of this is somewhat but not very
interpretable (e.g. I know that tuning this learning rate here or this
regularization here helped the model, but can I describe why it actually
helped predict players on a football field?)

However, there are some really big problems we were not able to fully
solve that I think would blow our previous results out of the water if
we could. These problems are the opposite: very interpretable but how
the hell do we solve these through features and architecture???

Before we descend into architecture and feature engineering madness,
let’s take a look. The italics are of the manifesto I made duirng model
creation. The normal text is what ended up happening.

**Pass Accuracy** (forecasting current direction vs ball landing
tradeoff):

*This is a really cool one. Naively, there are two ways you can predict
where a targeted receiver ends up: drawn a line between the last known
time step to the ball landing spot OR continue the receiver’s current
path and physics. Pros to using ball landing: he is likely going to end
up near where the ball lands, as this is his ultimate goal, somewhat
independent of where the nearest neighbors are. Cons to using ball
landing: the pass could be bad or tipped or something and the ball lands
away from where the receiver ends up. From what I’ve found: the receiver
is probably always going to go to the ball, but sometimes it is
impossible given their physics/momentum not being able to get there or
some other factor (e.g. tipped ball). Looking at the scatter plot
results, the model does a really good job of integrating the current
physics/momentum into this ball landing spot. However, it usually draws
the receiver right toward the spot of the ball. In a good amount of
cases, this is not where the receiver ends up.* *What are the ways we
could find signal for whether the receiver will end up where the ball
lands or not? Two ideas. One: modeling physics more precisely should be
able to tell the model if it is physically capable of changing
directions/speed/accel to the ball landing spot or not. A well-trained
model would hopefully see the ball landing spot and say “alright, the
player might get close but won’t get all the way there”. Not sure if we
can do better here, but it would be great. Second: we try to identify
whether passes will be incomplete. This is hard since we don’t have
labels for incomplete passes, but potentially not impossible. If we can
use clustering or figure out some way to differentiate plays with a
feasible and infeasible catch proposition for a player, we could feed
this signal into the model and have it learn.* In the end, I tried to
compute a bunch of different physics features, they weren’t that
powerful. I did not try the clustering method for this one, but it would
be interesting in the future.

This here is an example of a potentially bad throw. We are predicting
McLaurin (Blue O) to come directly toward the ball landing spot.
However, his actual route is to take a softer loop. As you can see in
the blue truth line, this ends up being away from the ball landing
location, likely meaning it was a bad pass that ended incomplete. So,
the model does a great job of modeling towards ball landing, but
sometimes it is a bad ball that the receiver does not or cannot get to.

<img src="bad_targ_rec_ex.png" alt="" width="60%" style="display: block; margin: auto;" />

<br>

**Stay in coverage or go toward the ball landing:** *In the scatter
plots, a major issue I have seen is the model trying to guess whether
the defender goes toward the ball or stays on its route. For example,
let’s say a CB is in-stride with his WR. However, his receiver does not
get targeted. The model usually says the defender will follow the ball
instead of his man. However, this is not the case many times. The
biggest reason I think is because the defender may not be looking back
at the ball when it is thrown and does not know where it is. So, he
keeps following his receiver instead of going to the ball. My idea to
solve this is to cluster defenders’ metrics to their NN on offense.
Maybe, we can classify what type of coverage the defender is in by these
metrics. Using these clusters as inputs, the model could learn whether
the defender is in tight coverage and will likely follow his man or
deviate and go towards the ball. I tried to get in one feature that
indicates whether the defender is facing the QB or not when the ball is
thrown. It improved predictions a little but not much. Anyways, another
hard problem but could really unlock a lot of improvement if we can find
signal.* Tried clustering for this. However, clusters were barely
differentiated from each other from the features I used. Like I said in
the notes, the flat out is-defender-looking-at-ball feature didn’t work
much on its own.

Great example here of how the model uses ball landing. Amari Burney is
in coverage (red X). As you can see, a normal forecast would have him
continuing straight forward since there is no sign of changing
directions. However, he goes towards the ball landing spot (the blue
star) instead. This is what actually happened, which is good to see:

<img src="good_ball_land_ex.png" alt="" width="60%" style="display: block; margin: auto;" />

This one is the big problem with this. The targeted receiver is Jaylen
Warren (purple O). In these predictions, we are predicting Daxton Hill
(Green X). Our model assumes that he will deviate from his man (gray O)
and go towards the flat. However, in reality, he went in the same
direction as his man. Likely, he wasn’t looking, didn’t know the ball
was thrown, and continued his path in coverage. If we can map this, we
can fix a huge hole in our model.

<img src="bad_ball_land_ex.png" alt="" width="60%" style="display: block; margin: auto;" />

<br>

**Step**: *There are certain plays where the model might be able to
improve its accuracy on picking up the step size of each time frame
better. For example, it does a good job of predicting direction, but it
underestimates how far away the player will be at each time step
(i.e. it thinks he will be slower or faster than he actually was. I
tried to fix this with the X/Y deltas, which might have worked a little.
Really, we need to find relationships in speed and accel. Maybe we could
find relationships between the focal player’s speed/accel and his NNs
too. Overall, this problem is tough to solve. I’m not really sure how
much it can improve, but it does account for error when you look at the
plots. It especially hurts as the play goes on. If it is a particularly
longer prediction window, the fact the model under/overestimates speed
compounds, leading to major errors the last few time steps.* This guy is
a little less fun but could definitely improve the model a lot.

Here, we are looking at defender Joshua Williams (orange X). The
prediction is going in the right direction and isn’t bad, but the fact
that the model can’t correctly identify the step size compounds our
RMSE. It did a really good job, but the play’s RMSE is 1.16 because of
this. Our goal is to be around \<0.8.

<img src="bad_step_ex.png" alt="" width="60%" style="display: block; margin: auto;" />

<br>

## Feature Engineering

Here are our features. These should be in roughly the same order as they
appear in the .py’s feature derivation function:

**Standardizing side of field**: first group of code (lowkey a lot)
moves all plays to the offense starts on the left side of the field and
defense starts on the right. Did this before anything. Just standardizes
the X and Ys better. Dir and O have to be rotated accordingly as well

**Sin/Cos for angles**: first takes the degree encodings of the original
variables, turns them into radians, and then turns them into sin and
cos.

**KNN Vars**: from a function defined earlier, this first goes thru for
each focal player, filters for their last time step, computes
differences in distance at that step between focal player and all other
players, and prints the unique IDs of the two closest players on offense
and two closest on defense. From there, we join these nearest neighbors’
features at each time step to the focal player df, based on that ID. At
this point in the function, we just have the NN’s X coord, Y coord,
speed, accel, dir, and o. These will be used for more complex derivation
later.

**Targeted Receiver and Passer Vars**: this is the same as the NN’s but
just for passer and targeted receiver. We take the same vars at each
time step, but this is a lot easier since we do not have to compute all
players’ distances. Will compute more complex features later.

**Center the X and Y coords**: to standardize our space even further, we
make the focal player at the last know time step the origin (0,0).
X_anchor and Y_anchor represent these time steps that should be
subtracted from everything. Change all X and Y coords for NNs, ball
landings, and other players accordingly. Angles don’t change.

**LOS to Endzone**: distance from current line of scrimmage to endzone
boundary for spatial awareness.

**Difference in angle metrics**: compute the differences between the
angles (in radians) between the focal player’s and the
NNs/TargRec/Passer. -1 represents a 180 degree difference in one
direction (facing/moving in opposite directions), 1 represents the same
the other way, and 0 means they are headed in the same direction. I
haven’t done this yet, but may just take the absolute value of this as
another feature. Lose some sense of direction but makes more sense if we
are just trying to capture difference. As a note, these here are only
computed for the same angle type (e.g. we compare the focal player’s dir
to the targeted receiver’s dir, not dir to o or anything).

**Focal vs Other players distances**: Euclidean distances between focal
player and NNs/TargRec/Passer.

**Directions to Other players**: compute angle (in sin and cos) to the
other players from the focal player.

**Heading towards Passer**: this stemmed from the theory that if a
player is facing a QB, they may be more receptive to following the
targeted receiver since they see where the ball is going, as opposed to
when their eyes are locked on their man and they just stick with him.
This is the same radian angle difference calculation but with the
absolute value taken. It also compares the orientation angle of the
focal player to the angle of which direction the passer is in.

**Ball Land Feats**: a bunch of physics comparing the ball landing spot
to the focal player. Mainly, Euclidean distance to that spot and the
sin/cos direction to that spot.

**Boundary features**: encodes how close the focal player is to the left
and right sideline. Also has features for how far from line of scrimmage
and endzone boundary.

**Computed change in distance feats at different windows**: I computed
raw change in distance over different intervals for X and Y (not
standardized for when time window is under step size)

**Computed speed feats at different windows** Same as above but divided
by step size to get true speed (e.g. how fast is player moving
horizontally and vertically over the last .1 second, .5 second, 1
second).

**Computed acceleration feats at different windows** Same as above but
divided speed (instead of distance) by step size to get acceleration
(e.g. how much a player is accelerating horizontally or vertically over
the last .1 second, .5 second, 1 second).

**Curvature feats at different windows**: compute curvature based on X
and Y speed and accel at different windows.

**Estimated Future displacement**: estimate where the player will end up
just using speed and accel cols from the last few time windows. Then at
each timestep, calculate how far away the player currently is from that
spot.

<br>

In the end, we only used the features that added the best accuracy. With
more time, we could have been a little more methodological about testing
combinations of features. However, usually in models like this you can
add more features without much worry of backfiring, so we included most.

X and Y centered were both very important, along with speed and
acceleration. Sin and Cos were the best way to include the heading and
direction of movement features. Including angles, speeds, accelerations,
and distances to the 2 Nearest Neighbors on offense and defense was
important (tried 1 but 2 was better). Including Sin/Cos angles to ball
landing were crucial in figuring out where the player ended up.
Including angles in relation to the passer helper moderately. Speeds at
different time steps were very helpful, although accelerations did not
add much. Adding things like distance to LOS and endzone helped a
little. Including categorical features like position and side of the
ball were also very helpful.

<br>

## Architecture Learnings

I’m gonna take a minute here to explain how we tuned this architecture
and all of its hyperparameters. This is how we figured out what
approaches and structure worked best. Most of this was figured out in a
separate notebook that used cross-validation. Some were figured out
after submitting our notebooks to Kaggle and seeing our score.

For the TCN itself, this is the only method I tried. I considered
methodologies like using XGBoost as a regressor chain, but the fact that
deep learning allows you to take in a set amount of inputs and modify
the prediction head to your needs/number of outputs kind of made this a
no-brainer. The fact that we only had about 30,000 observations made it
a little risky (since we’d rather have at least around 100,000 for deep
learning usually), but we think it came out alright.

For outputs, predicting X and Y deltas instead of X and Ys was the best.
This was a more consistent and standardized variable that led to way
better results in validation.

For the model, we considered splitting up the model between training one
for the receivers and one for the defenders (two separate models). The
results for this were about the same so we decided to keep everything in
one model.

Inside the temporal blocks, two convolutional layers worked the best. We
experimented with more but this seemed to be optimal.

For regularization, both Batch Norm and Dropout worked best, as opposed
to one or the other. We also experimented with making dropout have
different rates for different layers, but this didn’t move the needle
much. A dropout rate of .2 worked the best. Different weight decays were
tried and 5e-4 worked best.

For number of temporal blocks, we went with 6 blocks with 128 layers for
each. It was between 5 and 6 blocks after tuning and 6 consistently
showed the best Kaggle results. We also tried different combinations of
layers (including descending of 128, 64, 32…; moderate of 128, 128, 64,
64…; and ascending of 64, 128…), but 128 consistently worked the best.
256 did not add much.

For past cap (number of timesteps to look in the past as features), 64
was the best. 128 overfit and 32 wasn’t enough, making the decision
easy.

Batch size of 128 was the best compared to 64 and 32.

Many learning rates were attempted. In the end, the rate of 3e-4 worked
best. One of our more successful ideas was trying decays for the
learning rate. Instead of keeping it at a constant for each epoch, the
idea is to start as a constant, and make it start decaying at a certain
point. This way, it can navigate during backpropogation to find an
optimal solution. Once it starts slowing down, you know it’s searched
pretty well with a faster learning rate and might not improve anymore.
So, decrease the learning rate here to drill down around the optimum it
has landed on so it can find subtle improvements. It actually worked
really well in cross-validation and submissions, so we landed on a
constant learning rate for 25 epochs before starting the decay function.

For epochs, results differed by submission. Usually, values around 55-75
worked best, and 60 was the number in our best submission.

We tried some fancy optimizers like AdamW and others, but the best ended
up being everyone’s favorite and simple Adam.

We can really get into the weeds for some of these, but those were the
basic ideas. I think tuning the architecture improved results by .10-.20
initially through the low hanging fruit of increasing epochs, but most
changes in everything else only accounted for about .02-.05 of an
improvement. Still helpful though.

<br>

## LLM Usage

Obviously, I used ChatGPT and Claude Code for a bunch of the
feature/tensor creations and architecture framework. This saved me a lot
of time to get the model up and running and allowed me to focus on my
own ideas for features and architecture.

<br>
