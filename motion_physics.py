"""Pilot-only wheel yaw-rate feedback. Human truth is not used by the servo."""
import numpy as np
import mujoco
from crowd_world import MovingWorld,CFG
class ServoWorld(MovingWorld):
 def __init__(self,s):super().__init__(s);self.turn_integral=0.
 def step(self,target):
  v,omega=target;h=self.model.opt.timestep
  self.command_speed+=float(np.clip(v-self.command_speed,-CFG['max_accel']*h,CFG['max_accel']*h));self.command_omega+=float(np.clip(omega-self.command_omega,-1.2*h,1.2*h))
  error=self.command_omega-float(self.data.qvel[5]);self.turn_integral=float(np.clip(self.turn_integral+error*h,-.5,.5))
  applied=float(np.clip(self.command_omega+2.*error+.8*self.turn_integral,-1.,1.))
  self.data.ctrl[:]=[(self.command_speed-.235*applied)/.1,(self.command_speed+.235*applied)/.1]
  self.data.mocap_pos[:,:2]=self.scenario.people(self.data.time+h);mujoco.mj_step(self.model,self.data)
