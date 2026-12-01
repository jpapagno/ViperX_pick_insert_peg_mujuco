Mujuco over Isaac Lab
1. GPU allowance would exceed when training with Isaac Lab
2. We don't have requiremnents to do a sim2real with this proj so we don't need higher vis fidelity that Isaac gives us over Mujuco
3. The arm asset was given in the requirements as a Mujuco MJCF file. So this lowers the work later on validating it if we imported a USD from this file. 

Downloaded this commit for the ViperX asset:
https://github.com/google-deepmind/mujoco_menagerie/commit/79a68d43c43bf2a2b281495be4c0fe7759506db2


Colision choice:
Using 64 geoms per hole as the colision mesh (on the outside of the hole) gives us an empty circle on the inside of the hole, perfect for peg insertion.
Options: we can use more or less geoms to represent this. With an inverse relationship with error vs number of geoms per hole.
More goems -> more computation required -> more accuracy. Basically the more goems, the closer the hole is to an actual circle and the less error we have. See docs\ref\collision\error.png
I went with 64 as a baseline, with a computed .012mm of maximum radial erorr 
This may be a thing I come back to and configure if the GPU is throtted or we need less error on the peg.

Friction ranking and coefficectients selected:
Geom	Priority	Sliding friction
Peg	0	0.3 (chosen)
Fixture	1	0.5
Left finger	1	0.8
Right finger	1	0.8
Table	1	0.4
We can switch to using pairwise selection of friction later on to specifically select friction betwene objects if we need.

codim=3 for all objects, since we are only picking and inserting this object, we only need sliding friction and not torsional or rolling friction. 
Using condim=4 for the gripper because that was the default for the arm but 3 for everything else.
"Although solimp="2 1 0.01" looks unusual, it is indeed what the original Menagerie model specifies. We should leave it alone for the baseline." for the gripper. something to test later

TODO maybe: run an experiment measuring the pentration until 5,10,15N of force given the contact params we modeled and aim for much under .025mm given the constraint of the insertion.

Gripper proportional gain:
from og: 300 to requirements 9740 to produce 12N. Not sure if this really will so something to verify