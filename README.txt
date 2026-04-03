本程序使用BGMM-NND方法进行地震分簇，如果使用请引用
Hou, J., Hu, F., Zang, Y., Meng, L , 2025, The Bayesian Gaussian mixture 
model with nearest-neighbor distance (BGMM-NND) algorithm: A new 
earthquake clustering method and its application to the Sichuan–Yunnan 
Block.[J] Earth and Planetary Physics, 9(4), 1–14.

数据输入
使用pd.read_csv()读入地震目录filestr + '_quake.csv' 地震目录名称以及路径请自行调整
该文件格式如下所示
lat,lon,depth,date,mag,year,month,day,day_num,time,cos_lat,cos_halflat,sin_halflat,cos_halflon,sin_halflon
35.4,118.72,-1,1970/1/8,2.1,1970,1,8,7.902083333,21:39:00,0.815127796,0.952661481,0.304033061,0.509642203,0.860386439
其中day num为以特定起始日期开始计算的天数，该日期选择不影响结果
cos lat以及之后系列为经纬度及其半值对应的三角函数值

参数设置
cluster_threshold 地震数量大于或等于该值的地震簇视为有效地震簇
weight RD TD决定震级，距离，时间权重，为经验参数
cal_eta()中batch size部分请依据运行环境调整

函数介绍
pd.read_csv()读入地震目录
cata.sort_values()以及cata.to_csv()防止地震目录时间上未完全排序导致错误
cal_eta()程序主体部分，使用BGMM_NND完成地震分簇生成nn_cata和c_list
其中前者记录了每个地震的地震类型以及其父节点和所属的簇的编号，后者是簇到地震的索引
cluster_attribute()用于计算簇的统计属性，其两个输出分别对应是否使用cluster_threshold筛选有效簇

结果输出
1.filestr + '_quake1.csv'
对输入地震目录按 day_num 排序后的结果，用于保证后续最近邻分析的时间顺序正确。
字段说明
lat 震中纬度
lon 震中经度
depth 震源深度
date 发震日期
mag 震级
year 年份
month 月份
day 日期中的日
day_num 相对时间序列值，用于计算事件间时间差。
time 发震时刻
cos_lat 纬度余弦
cos_halflat 半纬度余弦
sin_halflat 半纬度正弦
cos_halflon 半经度余弦
sin_halflon 半经度正弦
本质是重新排序结果，如果已经确保时间正序可以跳过，格式与输入完全一致

2.filestr + '_BGMM_NND_nncata.csv'
地震事件级结果目录。记录每个地震事件的最近邻关系、父事件、所属簇编号、树深和事件类型等信息。
字段说明
meta 当前事件与最优父事件的最最近邻量
parent 当前事件的父事件索引，即最可能触发该事件的上游事件 
num_off 当前事件直接触发的后代事件数
meta_1 不考虑震级权重时的最小综合最近邻量
lg_r_1 不考虑震级权重时的距离项
lg_t_1 不考虑震级权重时的时间项。
parent1 不考虑震级权重时的父事件索引
lg_r_加权后的距离项
lg_t_加权后的时间项
w_m震级项权重
mag 当前事件震级
etas 全部候选父事件后的累加最近邻统计量
lg_r 还原距离权重后的距离对数值
lg_t 还原时间权重后的时间对数值
lg_R_距离项与部分震级项组合后的量
lg_T_时间项与部分震级项组合后的量
type 事件类型。0 为触发型事件，非 0 为背景型事件，首事件记为 -1。
repeat 时间项与距离项之差，用于表征事件更偏时间集中还是空间集中
c_index 当前事件所属簇编号
root 当前事件所属簇的根事件索引
t_depth 当前事件在触发树中的层深
extend_type 当前事件在树结构中的位置类型。0 为孤立背景事件，1 为根节点背景事件，2 为中间节点，3 为叶节点，首事件记为 -1
prod_factor 根据后代数量与震级构造的生产力指标

3,4.filestr + '_BGMM_NND_clist.csv' 和 filestr + '_BGMM_NND_clist.txt'
两种格式记录的地震簇目录，每一行代表一个地震簇，其中数字对应在quake1目录中的地震索引

5,6.filestr + '_BGMM_NND_clustercata.csv'和filestr + '_BGMM_NND_cluster5cata.csv'
地震簇的统计结果目录。每一行对应一个地震簇,与filestr + '_BGMM_NND_clist.*'按行顺序对应，后者做了地震数量筛选(>=5)
字段说明
size 簇内事件数
root 簇根事件索引
ave_lon 簇内事件平均经度
ave_lat 簇内事件平均纬度
ave_depth 簇内事件平均深度
end_index 簇中最后一个事件索引
start_t 簇起始时间，对应根事件的 day_num
end_t 簇结束时间，对应最后一个事件的 day_num
duration 簇持续时间，等于 end_t - start_t
main_index 主震索引，即簇内最大震级事件
main_mag 主震震级
ke 能量均匀度指标，由地震矩归一化熵计算得到
main_index_in_cluster 主震在该簇事件序列中的位置
fore_num 前震数，即主震前的事件数
fore_proportion 前震数占簇规模的比例
fore_duration 从簇开始到主震发生的时间跨度
after_num 余震数，即主震后的事件数
after_proportion 余震数占簇规模的比例
after_duration 从主震到簇结束的时间跨度
max_fore_mag 前震中最大震级
max_fore_index 最大前震索引
fore_dM 主震与最大前震的震级差
max_after_mag 余震中最大震级
max_after_index 最大余震索引
after_dM 主震与最大余震的震级差
leaf_num 簇内叶节点数量，即没有后代的末端事件数
ave_ld 叶节点平均层深
ave_meta 簇内 meta 的平均值

绘图脚本说明
该脚本为绘图示例脚本
用于从 BGMM-NND 的事件级结果文件 `*_nncata.csv` 中，绘制两幅横向排列的示例子图：
1. 左图：全部事件的 meta 直方图
2. 右图：使用 lg_T_ 和 lg_R_ 绘制的 T*-R* 分布图
输入文件通常来自 BGMM-NND 正式程序输出目录
如何调用
1. 直接显示图像
`python plot_example_eta_tr_panels.py 路径\xxx_BGMM_NND_nncata.csv`
2. 保存为图片
`python plot_example_eta_tr_panels.py 路径\xxx_BGMM_NND_nncata.csv --output outputs\example_eta_tr_panels.png`
如何手动指定直线
脚本默认会自动计算参考值，并同时用于：
- 左图红色竖线
- 右图红色斜线
1. 完全手动指定
`python plot_example_eta_tr_panels.py 路径\xxx_BGMM_NND_nncata.csv --reference-value -2.0`
2. 自动值基础上微调
`python plot_example_eta_tr_panels.py 路径\xxx_BGMM_NND_nncata.csv --reference-offset -0.2`
说明：
- `--reference-value` 优先级更高
- 如果提供了 `--reference-value`，则不再使用自动参考值
左图
- 绘制全部事件的 `meta` 分布直方图
- 横轴为 `eta*`
- 纵轴为频率
- 红色竖线表示参考值
右图
- 绘制全部事件的 `lg_T_` 与 `lg_R_` 分布
- 横轴为 Rescaled Time, `T*`
- 纵轴为 Rescaled Distance, `R*`
- 颜色来自核密度估计，用于突出高密度区域
- 红色斜线与左图参考值对应







