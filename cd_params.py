import argparse
import os

import cupy as cp
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import BayesianGaussianMixture

np.set_printoptions(threshold=np.inf)

parm = "BGMM_NND"
weight = 0.76
RD = 1.3
TD = 0.74

INT_MAX = 2**31 - 1
cluster_threshold = 5

filestr = "filestr"
dirs = os.path.join("cd_data", filestr)


def _cluster_stem(k=100):
    suffix = "" if k == 100 else str(k)
    return f"{filestr}_{parm}{suffix}"


def cal_eta(catalog, n_components=2):
    ori_dnum = cp.array([catalog["day_num"]])
    ori_clat = cp.array([catalog["cos_lat"]])
    ori_chlat = cp.array([catalog["cos_halflat"]])
    ori_shlat = cp.array([catalog["sin_halflat"]])
    ori_chlon = cp.array([catalog["cos_halflon"]])
    ori_shlon = cp.array([catalog["sin_halflon"]])
    m = cp.array([catalog["mag"]])

    batch_size = max(1, int(400000 / len(ori_dnum[0])))
    batch = int(np.ceil(len(ori_dnum[0]) / batch_size))
    parent = [[0]]
    lg_r_ = [[10]]
    lg_t_ = [[20]]
    parent1 = [[0]]
    lg_r_1 = [[10]]
    lg_t_1 = [[20]]
    min_lg_eta = [[20]]
    min_lg_eta_1 = [[20]]
    etas = [[20]]
    print("batch_size =", batch_size, ", batch =", batch)

    for batch_index in range(batch):
        print(f"第{batch_index + 1}批, 共{batch}批")
        b1 = max(batch_index * batch_size, 1)
        b2 = min((batch_index + 1) * batch_size, len(ori_dnum[0]))

        temp1 = cp.multiply(ori_shlat.transpose(), ori_chlat[:, b1:b2])
        temp1 = temp1 - cp.multiply(ori_chlat.transpose(), ori_shlat[:, b1:b2])
        temp1 = cp.square(temp1)
        temp2 = cp.multiply(ori_shlon.transpose(), ori_chlon[:, b1:b2])
        temp2 = temp2 - cp.multiply(ori_chlon.transpose(), ori_shlon[:, b1:b2])
        temp2 = cp.square(temp2)
        temp2 = cp.multiply(temp2, ori_clat.transpose())
        temp2 = cp.multiply(temp2, ori_clat[:, b1:b2])
        temp1 = temp1 + temp2
        temp1 = cp.sqrt(temp1)
        temp1 = 2 * 6371 * cp.arcsin(temp1)
        temp1 = cp.log10(temp1)
        temp1[cp.isnan(temp1)] = 100000
        temp1[cp.isinf(temp1)] = 100000

        temp2 = ori_dnum[:, b1:b2] - ori_dnum.transpose()
        temp2 = cp.log10(temp2)
        temp2[cp.isnan(temp2)] = 100000
        temp2[cp.isinf(temp2)] = 100000

        lg_eta_temp = TD * temp2 + RD * temp1 - weight * m.transpose()
        lg_eta_temp_ = TD * temp2 + RD * temp1
        parent_temp = cp.argmin(lg_eta_temp, axis=0)
        parent_temp_ = cp.argmin(lg_eta_temp_, axis=0)
        eta_sum = -cp.log10(cp.sum(cp.power(10, -lg_eta_temp), axis=0))
        lg_eta_temp = lg_eta_temp.min(axis=0)
        lg_eta_temp_ = lg_eta_temp_.min(axis=0)
        index = np.arange(0, len(parent_temp))
        temp1_0 = RD * temp1[[parent_temp], [index]][0]
        temp2_0 = TD * temp2[[parent_temp], [index]][0]
        index_ = np.arange(0, len(parent_temp_))
        temp1_1 = RD * temp1[[parent_temp_], [index_]][0]
        temp2_1 = TD * temp2[[parent_temp_], [index_]][0]

        parent.append(cp.asnumpy(parent_temp))
        lg_r_.append(cp.asnumpy(temp1_0))
        lg_t_.append(cp.asnumpy(temp2_0))
        parent1.append(cp.asnumpy(parent_temp_))
        lg_r_1.append(cp.asnumpy(temp1_1))
        lg_t_1.append(cp.asnumpy(temp2_1))
        min_lg_eta.append(cp.asnumpy(lg_eta_temp))
        min_lg_eta_1.append(cp.asnumpy(lg_eta_temp_))
        etas.append(cp.asnumpy(eta_sum))

    parent = np.concatenate(parent).astype(int)
    lg_r_ = np.concatenate(lg_r_)
    lg_t_ = np.concatenate(lg_t_)
    parent1 = np.concatenate(parent1).astype(int)
    lg_r_1 = np.concatenate(lg_r_1)
    lg_t_1 = np.concatenate(lg_t_1)
    min_lg_eta = np.concatenate(min_lg_eta)
    min_lg_eta_1 = np.concatenate(min_lg_eta_1)
    etas = np.concatenate(etas)
    weight_m = cp.asnumpy(-weight * (m.transpose()[parent].transpose())[0])
    repeat = lg_t_ - lg_r_

    if weight == 0:
        x1 = np.stack((lg_t_[1:] / TD, lg_r_[1:] / RD, weight_m[1:]), axis=-1)
    else:
        x1 = np.stack((lg_t_[1:] / TD, lg_r_[1:] / RD, weight_m[1:] / (-weight)), axis=-1)
    pca1 = PCA(n_components=2, copy=True, whiten=True)
    x_pca1 = pca1.fit_transform(x1)
    x2 = np.stack((etas[1:], min_lg_eta[1:]), axis=-1)
    pca2 = PCA(n_components=2, copy=True, whiten=True)
    x_pca2 = pca2.fit_transform(x2)
    x_pca = np.hstack((x_pca1, x_pca2))

    print(np.mean(x_pca, axis=0))
    print(np.std(x_pca, axis=0))
    gmm = BayesianGaussianMixture(n_components=n_components, covariance_type="full", max_iter=5000)
    gmm.fit(x_pca)
    event_type = gmm.predict(x_pca)

    event_type = -event_type - 1
    temp = etas[1:]
    arr = np.array([np.mean(temp[event_type == -i]) for i in range(1, n_components + 1)])
    sorted_indices = np.argsort(arr)
    for i in range(n_components):
        event_type[event_type == -sorted_indices[i] - 1] = i
    event_type = np.insert(event_type, 0, -1)

    num_offspring = np.zeros(len(parent), dtype=int)
    for index in parent[event_type == 0]:
        num_offspring[index] = num_offspring[index] + 1

    temp = num_offspring.copy()
    temp[temp == 0] = 0.1
    prod_factor = np.log(temp) / catalog["mag"].values
    prod_factor[prod_factor < 0] = -1

    extend_type = 2 * np.ones(len(min_lg_eta))
    back_index = np.argwhere(event_type != 0).transpose()[0]
    cluster = np.zeros(len(min_lg_eta), dtype=int)
    cluster_counter = 0
    root = parent.copy()
    root[back_index] = back_index
    tree_depth = np.zeros(len(parent), dtype=int)
    tree_depth[back_index] = -1
    cluster_list = []

    for i in range(len(parent)):
        if event_type[i] != 0:
            if num_offspring[i] != 0:
                extend_type[i] = 1
                cluster_list.append([])
                cluster[i] = cluster_counter
                cluster_counter += 1
            else:
                extend_type[i] = 0
                cluster[i] = -1
        elif num_offspring[i] == 0:
            extend_type[i] = 3

        tree_depth[i] = tree_depth[root[i]] + 1
        current = i
        while root[current] != current:
            current = root[current]
        root[i] = current
        cluster[i] = cluster[root[i]]
        if event_type[i] == 0 or num_offspring[i] != 0:
            cluster_list[cluster[i]].append(int(i))

    extend_type[0] = -1
    nn_catalog = pd.DataFrame(
        {
            "meta": min_lg_eta,
            "parent": parent,
            "num_off": num_offspring,
            "meta_1": min_lg_eta_1,
            "lg_r_1": lg_r_1,
            "lg_t_1": lg_t_1,
            "parent1": parent1,
            "lg_r_": lg_r_,
            "lg_t_": lg_t_,
            "w_m": weight_m,
            "mag": catalog["mag"],
            "etas": etas,
            "lg_r": lg_r_ / RD,
            "lg_t": lg_t_ / TD,
            "lg_R_": lg_r_ + 0.5 * weight_m,
            "lg_T_": lg_t_ + 0.5 * weight_m,
            "type": event_type,
            "repeat": repeat,
            "c_index": cluster,
            "root": root,
            "t_depth": tree_depth,
            "extend_type": extend_type,
            "prod_factor": prod_factor,
        }
    )

    stem = _cluster_stem()
    nn_catalog.to_csv(os.path.join(dirs, f"{stem}_nncata.csv"), index=False)
    c_list = pd.DataFrame(cluster_list)
    c_list.to_csv(os.path.join(dirs, f"{stem}_clist.csv"), index=False, header=False)
    with open(os.path.join(dirs, f"{stem}_clist.txt"), "w") as file:
        for cluster_members in cluster_list:
            ctxt = str(cluster_members).replace("[", "").replace("]", "")
            ctxt = ctxt.replace("'", "").replace(",", "") + "\n"
            file.write(ctxt)

    print("完成原始目录近邻性寻找和簇索引")
    return nn_catalog, cluster_list


def cluster_attribute(catalog, nn_catalog, cluster_list, k=100):
    size = np.array([len(cluster) for cluster in cluster_list], dtype=int)
    root = np.array([cluster[0] for cluster in cluster_list], dtype=int)
    ave_lon = np.array([np.mean(catalog["lon"][cluster]) for cluster in cluster_list])
    ave_lat = np.array([np.mean(catalog["lat"][cluster]) for cluster in cluster_list])
    ave_depth = np.array([np.mean(catalog["depth"][cluster]) for cluster in cluster_list])
    ave_meta = np.array([np.mean(nn_catalog["meta"][cluster]) for cluster in cluster_list])

    end_index = np.array([cluster[-1] for cluster in cluster_list], dtype=int)
    start_t = catalog["day_num"][root].values
    end_t = catalog["day_num"][end_index].values
    duration = end_t - start_t

    main_index = np.array([catalog["mag"][cluster].idxmax() for cluster in cluster_list], dtype=int)
    main_mag = catalog["mag"][main_index].values
    main_index_in_cluster = np.array(
        [cluster_list[i].index(main_index[i]) for i in range(len(cluster_list))],
        dtype=int,
    )

    fore_num = main_index_in_cluster
    fore_proportion = fore_num / size
    fore_duration = catalog["day_num"][main_index].values - start_t
    after_num = size - main_index_in_cluster - 1
    after_proportion = after_num / size
    after_duration = duration - fore_duration

    max_fore_mag = main_mag.copy()
    max_fore_index = main_index.copy()
    fore_dM = np.zeros(len(cluster_list))
    max_after_mag = main_mag.copy()
    max_after_index = main_index.copy()
    after_dM = np.zeros(len(cluster_list))
    leaf_num = np.ones(len(cluster_list), dtype=int)
    ave_ld = np.ones(len(cluster_list))

    energy = np.power(10, 1.5 * catalog.mag.values + 11.8)
    sum_energy = np.array([np.sum(energy[cluster]) for cluster in cluster_list])
    prob = energy / sum_energy[nn_catalog.c_index]
    log_prob = np.log2(prob)
    ke = np.array([(-np.sum(prob[cluster] * log_prob[cluster]) / np.log2(len(cluster))) for cluster in cluster_list])

    for i in range(len(cluster_list)):
        if main_index_in_cluster[i] != 0:
            max_fore_mag[i] = max(catalog["mag"][cluster_list[i][0 : main_index_in_cluster[i]]])
            max_fore_index[i] = catalog["mag"][cluster_list[i][0 : main_index_in_cluster[i]]].idxmax()
            fore_dM[i] = main_mag[i] - max_fore_mag[i]
        if main_index_in_cluster[i] != (size[i] - 1):
            max_after_mag[i] = max(catalog["mag"][cluster_list[i][(main_index_in_cluster[i] + 1) :]])
            max_after_index[i] = catalog["mag"][cluster_list[i][(main_index_in_cluster[i] + 1) :]].idxmax()
            after_dM[i] = main_mag[i] - max_after_mag[i]
        if size[i] == 2:
            continue
        leaf_num[i] = len(nn_catalog["num_off"][cluster_list[i]][nn_catalog["num_off"] == 0])
        ave_ld[i] = np.mean(nn_catalog["t_depth"][cluster_list[i]][nn_catalog["num_off"] == 0])

    cluster_catalog = pd.DataFrame(
        {
            "size": size,
            "root": root,
            "ave_lon": ave_lon,
            "ave_lat": ave_lat,
            "ave_depth": ave_depth,
            "end_index": end_index,
            "start_t": start_t,
            "end_t": end_t,
            "duration": duration,
            "main_index": main_index,
            "main_mag": main_mag,
            "ke": ke,
            "main_index_in_cluster": main_index_in_cluster,
            "fore_num": fore_num,
            "fore_proportion": fore_proportion,
            "fore_duration": fore_duration,
            "after_num": after_num,
            "after_proportion": after_proportion,
            "after_duration": after_duration,
            "max_fore_mag": max_fore_mag,
            "max_fore_index": max_fore_index,
            "fore_dM": fore_dM,
            "max_after_mag": max_after_mag,
            "max_after_index": max_after_index,
            "after_dM": after_dM,
            "leaf_num": leaf_num,
            "ave_ld": ave_ld,
            "ave_meta": ave_meta,
        }
    )

    stem = _cluster_stem(k)
    cluster_catalog.to_csv(os.path.join(dirs, f"{stem}_clustercata.csv"), index=False)
    cluster_cut_catalog = cluster_catalog[cluster_catalog["size"] >= cluster_threshold].reset_index(drop=True)
    cluster_cut_catalog.to_csv(os.path.join(dirs, f"{stem}_cluster{cluster_threshold}cata.csv"), index=False)
    return cluster_catalog, cluster_cut_catalog


def run_pipeline(filestr_value, base_dir="cd_data"):
    global filestr, dirs

    filestr = filestr_value
    dirs = os.path.join(base_dir, filestr)
    os.makedirs(dirs, exist_ok=True)

    catalog = pd.read_csv(os.path.join(dirs, f"{filestr}_quake.csv"))
    catalog = catalog.sort_values(by="day_num").reset_index(drop=True)
    catalog.to_csv(os.path.join(dirs, f"{filestr}_quake1.csv"), index=False, encoding="utf-8-sig")

    nn_cata, clist = cal_eta(catalog)
    clist = []
    with open(os.path.join(dirs, f"{_cluster_stem()}_clist.txt")) as f:
        for line in f.readlines():
            clist.append(list(map(int, line.split())))
    cluster_cata, cluster_cut_cata = cluster_attribute(catalog, nn_cata, clist)
    return nn_cata, cluster_cata, cluster_cut_cata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the cleaned BGMM-NND pipeline.")
    parser.add_argument("filestr", help="Dataset stem under the base directory.")
    parser.add_argument("--base-dir", default="cd_data", help="Directory containing the dataset folder.")
    args = parser.parse_args()
    run_pipeline(args.filestr, args.base_dir)
