"""Programmatic MJCF; all poses in metres, angles in radians."""
def model_xml(s,barrier=False):
 walls=[]
 for i,(a,b,c,d) in enumerate(s.obstacles):
  walls.append(f'<geom name="wall_{i}" type="box" pos="{(a+c)/2} {(b+d)/2} 1" size="{(c-a)/2} {(d-b)/2} 1" rgba=".88 .88 .81 1" group="1"/>')
  walls.append(f'<geom type="box" pos="{(a+c)/2} {(b+d)/2} 2.025" size="{(c-a)/2+.025} {(d-b)/2+.025} .025" rgba=".70 .56 .36 1" group="1"/>')
 if barrier:walls.append('<geom name="test_barrier" type="box" pos="2 0 .8" size=".10 1 .8" group="1"/>')
 for i,(x,y) in enumerate([(1.4,4.2),(8.1,4.1),(1.2,-2.8),(8.7,-2.8)]):
  walls.append(f'<geom name="table_{i}" type="cylinder" pos="{x} {y} .77" size=".61 .045" rgba=".76 .64 .45 1" group="1"/><geom type="cylinder" pos="{x} {y} .37" size=".08 .37" rgba=".55 .48 .32 1" group="1"/>')
  for sign in [-1,1]:
   yy=y+sign*.83
   walls.append(f'<geom type="box" pos="{x} {yy} .44" size=".21 .21 .04" rgba=".21 .45 .38 1" group="1"/><geom type="box" pos="{x} {yy+sign*.18} .73" size=".21 .035 .24" rgba=".21 .45 .38 1" group="1"/>')
 return f'''<mujoco model="Occlusion restaurant physical prototype">
<compiler angle="radian"/><option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="60"><flag nativeccd="enable"/></option>
<visual><global offwidth="960" offheight="640"/><quality shadowsize="2048"/><headlight diffuse=".5 .5 .5" ambient=".3 .3 .3" specular=".1 .1 .1"/></visual>
<default><geom friction=".9 .005 .0001" solref=".006 1" solimp=".95 .99 .001"/><joint damping=".01"/></default>
<asset><texture type="skybox" builtin="gradient" rgb1=".68 .74 .70" rgb2=".90 .92 .86" width="512" height="3072"/><texture type="2d" name="tiles" builtin="checker" rgb1=".85 .86 .80" rgb2=".89 .90 .84" width="512" height="512"/><material name="floor_mat" texture="tiles" texrepeat="12 12" reflectance=".05"/></asset>
<worldbody><light pos="2 -3 8" dir=".1 .2 -1" diffuse=".9 .85 .75"/><light pos="7 5 7" dir="-.2 -.1 -1" diffuse=".5 .55 .5"/>
<geom name="floor" type="plane" size="12 12 .1" material="floor_mat" friction=".005 .001 .0001" group="3"/>
<camera name="overview" pos="12 -13 12" xyaxes=".85 .52 0 -.30 .49 .82" fovy="42"/>
{''.join(walls)}
<body name="robot" pos="{s.start[0]} {s.start[1]} .20"><freejoint name="base"/>
<inertial pos="0 0 .14" mass="8" diaginertia=".20 .22 .18"/>
<geom name="chassis" type="cylinder" pos="0 0 .025" size=".27 .075" rgba=".17 .25 .23 1" group="0"/>
<geom name="caster_front" type="sphere" pos=".215 0 -.155" size=".045" rgba=".15 .18 .17 1" friction=".005 .001 .0001" group="0"/>
<geom name="caster_back" type="sphere" pos="-.215 0 -.155" size=".045" rgba=".15 .18 .17 1" friction=".005 .001 .0001" group="0"/>
<geom type="box" pos="0 0 .19" size=".235 .21 .025" rgba=".94 .94 .88 1" group="0"/>
<geom type="box" pos="0 0 .48" size=".235 .21 .025" rgba=".94 .94 .88 1" group="0"/>
<geom type="box" pos="0 0 .77" size=".235 .21 .025" rgba=".94 .94 .88 1" group="0"/>
<geom type="box" pos="-.18 -.16 .48" size=".02 .02 .30" rgba=".26 .49 .40 1" group="0"/>
<geom type="box" pos="-.18 .16 .48" size=".02 .02 .30" rgba=".26 .49 .40 1" group="0"/>
<geom name="head" type="box" pos="0 0 .92" size=".23 .20 .07" rgba=".94 .94 .88 1" group="0"/>
<geom type="box" pos=".232 0 .92" size=".008 .145 .04" rgba=".08 .21 .20 1" group="0"/>
<camera name="robot_rgb" pos=".27 0 .94" xyaxes="0 -1 0 0 0 1" fovy="90"/>
<body name="wheel_left" pos="0 .235 -.10"><joint name="left_joint" type="hinge" axis="0 1 0"/><geom name="left_wheel" type="cylinder" size=".10 .035" quat=".70710678 .70710678 0 0" mass=".20" rgba=".08 .12 .11 1" group="0"/></body>
<body name="wheel_right" pos="0 -.235 -.10"><joint name="right_joint" type="hinge" axis="0 1 0"/><geom name="right_wheel" type="cylinder" size=".10 .035" quat=".70710678 .70710678 0 0" mass=".20" rgba=".08 .12 .11 1" group="0"/></body>
</body>
<body name="pedestrian" mocap="true" pos="{s.pedestrian(0)[0]} {s.pedestrian(0)[1]} 0">
<geom name="ped_collision" type="capsule" fromto="0 0 .30 0 0 1.35" size=".25" rgba=".43 .60 .60 1" group="2"/>
<geom name="ped_head" type="sphere" pos="0 0 1.65" size=".15" rgba=".78 .61 .45 1" group="2"/>
</body></worldbody>
<actuator><velocity name="left_motor" joint="left_joint" kv="1.0" ctrlrange="-11 11" forcerange="-2 2"/><velocity name="right_motor" joint="right_joint" kv="1.0" ctrlrange="-11 11" forcerange="-2 2"/></actuator>
</mujoco>'''
