"""A* route from explicitly known static geometry; no pedestrian state."""
import heapq,math
import numpy as np
from ocnav.geometry import segment_rect

def astar_route(start,goal,obstacles,radius=.42,pitch=.20):
 def cell(p):return tuple(int(round(x/pitch)) for x in p)
 def xy(c):return np.array(c,float)*pitch
 a,b=cell(start),cell(goal);queue=[(0.,a)];parent={};cost={a:0.};closed=set()
 dirs=[(x,y) for x in [-1,0,1] for y in [-1,0,1] if x or y]
 while queue:
  _,u=heapq.heappop(queue)
  if u in closed:continue
  closed.add(u)
  if u==b:
   path=[u]
   while path[-1]!=a:path.append(parent[path[-1]])
   pts=[np.array(start)]+[xy(c) for c in path[::-1]]+[np.array(goal)]
   return np.array(pts)
  for dx,dy in dirs:
   v=(u[0]+dx,u[1]+dy);p=xy(v)
   if not(.1<=p[0]<=10.2 and -2<=p[1]<=6.5):continue
   if any(segment_rect(xy(u),p,r,radius) for r in obstacles):continue
   c=cost[u]+pitch*math.hypot(dx,dy)
   if c<cost.get(v,math.inf):cost[v]=c;parent[v]=u;heapq.heappush(queue,(c+np.linalg.norm(p-xy(b)),v))
 return np.array([start])
