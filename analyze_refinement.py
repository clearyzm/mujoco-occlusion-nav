"""Report preserved D/E tests and separately labelled local-motion development."""
from pathlib import Path
import json,gzip,hashlib
import numpy as np
R=Path(__file__).parent;out=R/'results/test';summary=json.loads((out/'summary.json').read_text());runs=[json.load(gzip.open(f,'rt')) for f in sorted(out.glob('crowd_*.json.gz'))];metrics=[r['metrics'] for r in runs]
frozen=json.loads((out/'pre_test_freeze.json').read_text());assert all(hashlib.sha256((R/n).read_bytes()).hexdigest()==h for n,h in frozen.items())
paired={}
for field in ['elapsed_s','waiting_s']:
 arr=np.array([[next(m[field] for m in metrics if m['method']=='E' and m['behavior']==b and m['seed']==s)-next(m[field] for m in metrics if m['method']=='D' and m['behavior']==b and m['seed']==s) for s in [830,831]] for b in ['continue','stop','reverse']]);rng=np.random.default_rng(931);boot=arr[rng.integers(0,3,(10000,3))].mean(axis=(1,2));paired[field]={'E_minus_D':float(arr.mean()),'exploratory_95_interval':np.quantile(boot,[.025,.975]).tolist()}
motion=json.loads((R/'results/motion/summary.json').read_text()) if (R/'results/motion/summary.json').exists() else []
freeze2=json.loads((R/'results/motion/terminal_fix_freeze.json').read_text());assert all(hashlib.sha256((R/n).read_bytes()).hexdigest()==h for n,h in freeze2.items())
result={'groups':summary['groups'],'paired':paired,'core_hashes_unchanged':True,'local_fix_hashes_unchanged':True,'motion_pilot':motion,'all_primary_seen_then_occluded':all(m['primary_seen_then_occluded'] for m in metrics+motion)}
(out/'analysis.json').write_text(json.dumps(result,indent=2))
text='''# MuJoCo 遮挡导航 v10 实验结果

本轮将保守观测关联 E 与原方法 D 比较，另外开发局部绕行 L。D/E 使用同一 RGB-D 感知、常速度不确定性预测和速度采样规划；E 限制长间隔关联距离、移除宽泛锚点捷径，仍保留未匹配旧轨迹的风险。身份切换减少可能以更多轨迹分裂和等待为代价。

## 已保留的 D/E 新测试

开发使用旧案例与种子810；验证820；测试830/831。三个行为共12回合，测试前冻结相关核心文件，之后未重跑此批测试。场景仍共享生成模板，不能称跨餐厅泛化。

| 方法 | 成功/总回合 | 碰撞事件/回合/总数 | 超时/总数 | 近失回合/总数 | 全回合平均等待 | 全回合平均终止时间 | 诊断身份切换 | 人物重新分配轨迹 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for g in summary['groups']:text+=f"| {g['method']} | {g['success']}/{g['n']} | {g['collision']}/{g['collision']}/{g['n']} | {g['timeout']}/{g['n']} | {g['near_miss']}/{g['n']} | {g['waiting']:.3f}s | {g['elapsed']:.3f}s | {g['id_switches']} | {g['reassignments']} |\n"
text+='''
E 降低了本批诊断身份切换，但增加等待、终止时间及轨迹分裂，不能称全面优于D。身份诊断仅用于独立评估：检测距真实人物0.6m以内、且最近两候选距离差超过0.15m时计入，不是标准MOT基准，真实身份不输入控制器。

按行为构成3个簇，每簇含两个种子的配对差值，10000次簇bootstrap，随机种子931。仅3簇，区间只作探索性描述。
'''
for k,v in paired.items():text+=f"- E−D，{k}：均值{v['E_minus_D']:.3f}s；探索性95%区间{v['exploratory_95_interval']}。\n"
text+='''
## 独立局部绕行试验

L使用已知静态地图A*参考路线、速度与转向采样以及轮式角速度反馈。八人场景中七名配角静止，主要行人继续运动、停下或折返；新增已知隔断挡住直线路线。它与D/E的移动人群和动作空间不同，不能合并排名。

终点修复只增加0.03/0.06/0.10等低速接近候选，并在未来轨迹中包含接近目标后的减速停车；不修改风险阈值0.12或成功判据。先修复850/continue已知失败案例，再固定代码扩展到其余行为及新种子851。这是开发验证，不是独立大规模测试或论文结果。

| 行为 | 种子 | 结果 | 碰撞事件 | 近失事件 | 回合时间 | 等待时间 | 最小包络间距 |
|---|---:|---|---:|---:|---:|---:|---:|
'''
for m in motion:text+=f"| {m['behavior']} | {m['seed']} | {'到达' if m['success'] else '碰撞' if m['collision'] else '超时'} | {m['collision_events']} | {m['near_encounter_events']} | {m['elapsed_s']:.3f}s | {m['waiting_s']:.3f}s | {m['min_clearance_m']:.3f}m |\n"
text+='''
原有三个850案例均以40.05秒超时，保留在results/motion_before_terminal_fix；更早的开发失败也分别保留。修复后的成功不抹去失败。该场景最多40秒，离散控制周期导致最终一次完整步进到40.05秒。

## 指标和限制

等待按实际前向速度低于0.05m/s累计，包含启动、转向原地调整与终点停稳。到达要求距目标小于0.12m且平面速度小于0.04m/s持续0.45s。近失按保守平面包络间距小于0.20m的连续区段计事件，碰撞来自MuJoCo实际接触；一次接触即终止，故每回合最多一次碰撞事件。平均时间包含失败与超时，不只取成功回合。

D/E沿固定通道控制速度；L有有限二维转向，但依赖已知地图、理想标定和定位、受控青色检测、脚本行人。它还不是通用餐厅自主导航。风险分数未校准成碰撞概率，深度自由空间是采样近似；没有按遮挡时间删除轨迹。零碰撞小样本不保证安全：每方法6回合时名义Wilson 95%上界约39%，同模板相关性进一步限制统计解释。

网页三维场景为实际日志重建，右侧图像才是MuJoCo实际相机输入。选焦点、姿态美术和折返评估信息仅影响展示，不进入控制。第一人称三维机位与原始RGB-D不是同一渲染器。未实现通用人物检测、外观重识别、约束强化学习或真实硬件部署。

原始证据：results/test、results/motion中的完整精度轨迹、RGB-D数组、相机标定、XML和指标。审计与页面检查报告单独保存；只对已通过的记录作通过声明。
'''
(R/'RESULTS_v10.md').write_text(text);print('Wrote RESULTS_v10.md;',len(metrics),'D/E runs;',len(motion),'motion runs')
