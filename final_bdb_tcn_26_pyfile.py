# %%
# Import packages

import numpy as np 
import pandas as pd 
from sklearn.neighbors import NearestNeighbors



import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))


# %%
# function to find who is closest to each player right when the ball is thrown
# so we can derive 1st and 2nd closest offensive asnd defensive player features

def add_sidewise_nearest_lastframe_multi(
    df: pd.DataFrame,
    group_cols=("game_id", "play_id"),   # multiple cols that define a play
    player_id_col="nfl_id",
    time_col="frame_id",
    side_col="player_side",               # e.g. "Offense"/"Defense"
    x_col="x",
    y_col="y",
    offense_value="Offense",
    defense_value="Defense",
    k=2,                                  # neighbors per side
    neighbor_feature_cols=("x", "y", "s", "a"),
) -> pd.DataFrame:
    
    """
    Inputs:
    - df = starting df
    - group_cols = cols that define play
    - player_id = player id col
    - time_col = column for timestep
    - side_col = player's off/def side
    - x_col = x coord
    - y_col = y coord
    - offensive_value = what defines offense
    - defenvie_value = what defines defense
    - k = number of nearest neighbors to find for both offensive and defensive
    - neighbor_feature_cols = features to carry over into output df

    Outputs:
    - final_df = df with desired nn feats
    """

    
    group_cols = tuple(group_cols)
    neighbor_feature_cols = tuple(c for c in neighbor_feature_cols if c in df.columns)

    # cols we wanna keep
    keep_cols = list({*group_cols, player_id_col, time_col, side_col, x_col, y_col, *neighbor_feature_cols})
    df_use = df.loc[:, [c for c in keep_cols if c in df.columns]].copy()

    # keep last timestamp for player
    idx = df_use.groupby(list(group_cols) + [player_id_col], sort=False)[time_col].idxmax()
    snap = df_use.loc[idx].reset_index(drop=True)

    out_blocks = []

    # process pbp data
    for _, g in snap.groupby(list(group_cols), sort=False):

        # get data in good format for indexing
        g = g.copy().reset_index(drop=True)
        n = len(g)
        if n == 0:
            continue

        coords = g[[x_col, y_col]].to_numpy(dtype=np.float32)
        ids    = g[player_id_col].to_numpy(dtype=object)
        side   = g[side_col].to_numpy()

        # to make sure output is all good (handle nans)
        def nan_mat(rows, cols, dtype=float): return np.full((rows, cols), np.nan, dtype=dtype)
        def obj_mat(rows, cols): return np.full((rows, cols), None, dtype=object)

        dist_off = nan_mat(n, k, np.float32)
        dist_def = nan_mat(n, k, np.float32)
        id_off   = obj_mat(n, k)
        id_def   = obj_mat(n, k)
        feat_off = {c: nan_mat(n, k, np.float32) for c in neighbor_feature_cols}
        feat_def = {c: nan_mat(n, k, np.float32) for c in neighbor_feature_cols}

        # function to go thru and process off or def
        def process_side(target_val, dist_out, id_out, feat_out_dict):
            
            """
            Inputs
            - target_val = target side (offense or defense)
            - dist_out =  recorded distances
            - id_out = recorded ids
            - feat_out_dict = features defined
            """

            # filter down for correct side
            mask = (side == target_val)
            idx_subset = np.flatnonzero(mask)
            m = idx_subset.size
            if m == 0:
                return

            sub_coords = coords[idx_subset]

            # distance differences
            diff = coords[:, None, :] - sub_coords[None, :, :]
            d2 = np.einsum('ijk,ijk->ij', diff, diff)

            # exclude self distances
            inv_map = np.full(n, -1, dtype=int)
            inv_map[idx_subset] = np.arange(m)
            rows_same_side = idx_subset
            d2[rows_same_side, inv_map[rows_same_side]] = np.inf

            # find k nearest
            k_eff = min(k, m)
            idx_k = np.argpartition(d2, kth=k_eff-1, axis=1)[:, :k_eff]
            d2_k  = np.take_along_axis(d2, idx_k, axis=1)
            order = np.argsort(d2_k, axis=1)
            idx_sorted = np.take_along_axis(idx_k, order, axis=1)
            d2_sorted  = np.take_along_axis(d2_k, order, axis=1)

            # write neighbor feats
            dist_out[:, :k_eff] = np.sqrt(d2_sorted, dtype=np.float32)
            id_out[:, :k_eff]   = ids[idx_subset][idx_sorted]

            if neighbor_feature_cols:
                sub_feat = g.iloc[idx_subset][list(neighbor_feature_cols)].to_numpy(dtype=np.float32)
                gathered = sub_feat[idx_sorted]
                for j, c in enumerate(neighbor_feature_cols):
                    feat_out_dict[c][:, :k_eff] = gathered[:, :, j]

        # run for off and def
        process_side(offense_value, dist_off, id_off, feat_off)
        process_side(defense_value, dist_def, id_def, feat_def)

        # append cols
        add_cols = {}
        for j in range(k):
            add_cols[f"dist_off_nn{j+1}"] = dist_off[:, j]
            add_cols[f"dist_def_nn{j+1}"] = dist_def[:, j]
            add_cols[f"{player_id_col}_off_nn{j+1}"] = id_off[:, j]
            add_cols[f"{player_id_col}_def_nn{j+1}"] = id_def[:, j]
            for c in neighbor_feature_cols:
                add_cols[f"{c}_off_nn{j+1}"] = feat_off[c][:, j]
                add_cols[f"{c}_def_nn{j+1}"] = feat_def[c][:, j]

        out_blocks.append(g.assign(**add_cols))
    
    # final df
    final_df = pd.concat(out_blocks, axis=0, ignore_index=True)

    return final_df


# %%
# big ass function to derive feats

def feat_deriv(df):
    
    """
    Inputs:
    - df: sad df that is not prepped for model

    Outputs:
    - new_df: happy df that is ready for the model
    - tmp_df: in between df to determine which cols were flipped and which weren't
    """


    # [1] Determine which cols we wanna flip (so off is always on left and def always on right)
    # this changes both positions and angles accordingly


    tmp_df = (
        df[df["frame_id"] == 1]
        .groupby(["play_id", "game_id", "player_side"])
        .agg(min_colname=("x", "min"))
        .reset_index()
    )

    tmp_df["other_min"] = (
        tmp_df.groupby(["play_id", "game_id"])["min_colname"].transform("sum") - tmp_df["min_colname"]
    )

    tmp_df["vs_other"] = np.where(
        tmp_df["min_colname"] > tmp_df["other_min"], "right_side",
        np.where(tmp_df["min_colname"] < tmp_df["other_min"], "left_side", "equal")
    )


    new_df = df.merge(tmp_df, on = ["play_id", "game_id", "player_side"], how = "left")
    new_df["x"] = np.where(
        (new_df["vs_other"] == "right_side") & (new_df["player_side"] == "Defense"), new_df["x"], 
        np.where(
            new_df["player_side"] == "Defense", 120 - new_df["x"],
            np.where(
                (new_df["vs_other"] == "left_side") & (new_df["player_side"] == "Offense"), new_df["x"], 120-new_df["x"]
                )
            )
    )
    new_df["y"] = np.where(
        (new_df["vs_other"] == "right_side") & (new_df["player_side"] == "Defense"), new_df["y"], 
        np.where(
            new_df["player_side"] == "Defense", 53.3 - new_df["y"],
            np.where(
                (new_df["vs_other"] == "left_side") & (new_df["player_side"] == "Offense"), new_df["y"], 53.3-new_df["y"]
                )
            )
    )
    new_df["o"] = np.where(
        (new_df["vs_other"] == "right_side") & (new_df["player_side"] == "Defense"), new_df["o"], 
        np.where(
            new_df["player_side"] == "Defense", (180 + new_df["o"]) % 360,
            np.where(
                (new_df["vs_other"] == "left_side") & (new_df["player_side"] == "Offense"), new_df["o"], (180 + new_df["o"]) % 360
                )
            )
    )
    new_df["dir"] = np.where(
        (new_df["vs_other"] == "right_side") & (new_df["player_side"] == "Defense"), new_df["dir"], 
        np.where(
            new_df["player_side"] == "Defense", (180 + new_df["dir"]) % 360,
            np.where(
                (new_df["vs_other"] == "left_side") & (new_df["player_side"] == "Offense"), new_df["dir"], (180 + new_df["dir"]) % 360
                )
            )
    )
    new_df["ball_land_x"] = np.where(
        (new_df["vs_other"] == "right_side") & (new_df["player_side"] == "Defense"), new_df["ball_land_x"], 
        np.where(
            new_df["player_side"] == "Defense", 120 - new_df["ball_land_x"],
            np.where(
                (new_df["vs_other"] == "left_side") & (new_df["player_side"] == "Offense"), new_df["ball_land_x"], 120-new_df["ball_land_x"]
                )
            )
    )
    new_df["ball_land_y"] = np.where(
        (new_df["vs_other"] == "right_side") & (new_df["player_side"] == "Defense"), new_df["ball_land_y"], 
        np.where(
            new_df["player_side"] == "Defense", 53.3 - new_df["ball_land_y"],
            np.where(
                (new_df["vs_other"] == "left_side") & (new_df["player_side"] == "Offense"), new_df["ball_land_y"], 53.3-new_df["ball_land_y"]
                )
            )
    )






    # [2] compute more geometrically friendly angles (radians/sin/cos)

    new_df["dir_rad"] = np.deg2rad(new_df["dir"])
    new_df["dir_sin"] = np.sin(new_df["dir_rad"])
    new_df["dir_cos"] = np.cos(new_df["dir_rad"])

    new_df["o_rad"] = np.deg2rad(new_df["o"])
    new_df["o_sin"] = np.sin(new_df["o_rad"])
    new_df["o_cos"] = np.cos(new_df["o_rad"])







    # [3] call the KNN computation and detive feats

    knn_computation = add_sidewise_nearest_lastframe_multi(
        new_df,
        group_cols=("game_id","play_id"),
        player_id_col="nfl_id",
        time_col="frame_id",
        side_col="player_side",
        offense_value="Offense",
        defense_value="Defense",
        k=2,
        neighbor_feature_cols=("nfl_id")
        #"x","y","s","a", "dir_rad", "o_rad", 
    )
    knn_computation = knn_computation.drop(["player_side", "frame_id", "x", "y"], axis=1)

    # merge knn ids to main df
    new_df = pd.merge(new_df, knn_computation, how="left", on=["game_id", "play_id", "nfl_id"])


    # merge other feats for our NNs based on those knn ids
    feature_cols = ["x", "y", "s", "a", "dir_rad", "o_rad"]
    group_cols = ["game_id", "play_id", "frame_id", "nfl_id",]

    merger = new_df[feature_cols + group_cols]

    nn_cols = ["nfl_id_off_nn1", "nfl_id_off_nn2", "nfl_id_def_nn1", "nfl_id_def_nn2"]
    for c in nn_cols:
        suffix = c[-7:]
        right = merger.rename(
            columns={
                "nfl_id": c,
                **{col: f"{col}_{suffix}" for col in feature_cols}
            }
        )
        new_df = new_df.merge(
            right,
            how="left",
            on=["game_id", "play_id", "frame_id", c]
        )



    

    # [3] create some more other player cols for targeted receiver and passer, similar to our KNN feats


    target_rec_merger = new_df.loc[new_df["player_role"]=="Targeted Receiver",["game_id", "frame_id", "play_id", "x", "y", "s", "a", "dir_rad", "o_rad"]]
    target_rec_merger = target_rec_merger.rename(columns={"x": "x_targ_rec", "y":"y_targ_rec", "s":"s_targ_rec", "a":"a_targ_rec", "dir_rad":"dir_rad_targ_rec", "o_rad":"o_rad_targ_rec"})
    new_df = new_df.merge(target_rec_merger, on = ["game_id", "play_id", "frame_id"], how = "left")

    passer_merger = new_df.loc[new_df["player_role"]=="Passer",["game_id", "frame_id", "play_id", "x", "y", "s", "a", "dir_rad", "o_rad"]]
    passer_merger = passer_merger.rename(columns={"x": "x_passer", "y":"y_passer", "s":"s_passer", "a":"a_passer", "dir_rad":"dir_rad_passer", "o_rad":"o_rad_passer"})
    new_df = new_df.merge(passer_merger, on = ["game_id", "play_id", "frame_id"], how = "left")




    # let's hammer down to just our players to predict

    new_df_before_filt = new_df.copy()
    new_df = new_df[new_df["player_to_predict"]==True]





    # [4] let's standardize our Xs and Ys to the player
    # so last time frame is 0,0 for our coordinates



    new_df = new_df.sort_values(["game_id", "play_id", "nfl_id", "frame_id"], ascending=True)
    new_df["x_anchor"] = new_df.groupby(["game_id", "play_id", "nfl_id"])["x"].transform("last")
    new_df["y_anchor"] = new_df.groupby(["game_id", "play_id", "nfl_id"])["y"].transform("last")

    # standardize yardline feat too
    new_df["absolute_yardline_number_2endzone"] = 120 - new_df["absolute_yardline_number"]


    # center them boys
    new_df = new_df.rename(columns={"ball_land_x":"x_ball_land","ball_land_y":"y_ball_land"})

    xy_cols = new_df.filter(regex=r'^[xy]').columns.tolist()
    xy_cols.remove("x_anchor")
    xy_cols.remove("y_anchor")
    for c in xy_cols:
        first_let = c[0]
        new_name = f"{c}_cent"
        anchor_name = f"{first_let}_anchor"
        new_df[new_name] = new_df[c] - new_df[anchor_name]





    # [5] compute differences in o and dir angles between our focal player and the other players

    diro_cols = ["dir_rad_off_nn1", "dir_rad_off_nn2", "dir_rad_def_nn1", "dir_rad_def_nn2", "o_rad_off_nn1", "o_rad_off_nn2", "o_rad_def_nn1", "o_rad_def_nn2", "dir_rad_targ_rec", "o_rad_targ_rec", "dir_rad_passer", "o_rad_passer"]
    for c in diro_cols:
        first_let = c[0]
        new_name = f"{c}_diff"
        if first_let == "d":
            new_df[new_name] = new_df[c] - new_df["dir_rad"]
            new_df[new_name] = ((new_df[new_name] + np.pi) % (2 * np.pi) - np.pi)/np.pi
        else:
            new_df[new_name] = new_df[c] - new_df["o_rad"]
            new_df[new_name] = ((new_df[new_name] + np.pi) % (2 * np.pi) - np.pi)/np.pi




    # [6] compute distances between our focal player and other players

    nn_list = ["off_nn1", "def_nn1", "off_nn2", "def_nn2", "targ_rec", "passer"]
    for c in nn_list:
        new_name = f"dist_{c}"
        x_name = f"x_{c}_cent"
        y_name = f"y_{c}_cent"
        new_df[new_name] = np.sqrt(
            (new_df["x_cent"] - new_df[x_name])**2 +
            (new_df["y_cent"] - new_df[y_name])**2
        )





    # [7] compute angles for the position diffs between focal player and other players

    for c in nn_list:
        new_name_x = f"xdist_{c}"
        new_name_y = f"ydist_{c}"
        new_name_angx = f"cos_2player_{c}"
        new_name_angy = f"sin_2player_{c}"
        x_name = f"x_{c}_cent"
        y_name = f"y_{c}_cent"
        new_df[new_name_x] = new_df["x_cent"] - new_df[x_name]
        new_df[new_name_y] = new_df["y_cent"] - new_df[y_name]
        new_df[new_name_angx] = np.divide(new_df[new_name_x], new_df[f"dist_{c}"], out=np.zeros_like(new_df[new_name_x]), where=new_df[f"dist_{c}"]>0)
        new_df[new_name_angy] = np.divide(new_df[new_name_y], new_df[f"dist_{c}"], out=np.zeros_like(new_df[new_name_y]), where=new_df[f"dist_{c}"]>0)




    # [8] one theory was that defenders not looking at passer will follow their assignment vs the ball
    # so compute whether the defender is looking in the QBs direction or not

    new_df["heading_comp2passer_abs"] = np.abs(new_df["o_cos"] * new_df["cos_2player_passer"] + new_df["o_sin"] * new_df["sin_2player_passer"])



    # [9] ball land distances from players and LOS

    new_df["dist_ball_land"] = np.sqrt(
            (new_df["x_cent"] - new_df["x_ball_land_cent"])**2 +
            (new_df["y_cent"] - new_df["y_ball_land_cent"])**2
        ) 


    new_df["dist_ball_land_2_los"] = new_df["x_ball_land"] - new_df["absolute_yardline_number"]

    new_df["x_ball_land_dist"] = new_df["x_cent"] - new_df["x_ball_land_cent"]
    new_df["y_ball_land_dist"] = new_df["y_cent"] - new_df["y_ball_land_cent"]
    new_df["ball_land_sin_2player"] = new_df["y_ball_land_dist"] / new_df["dist_ball_land"]
    new_df["ball_land_cos_2player"] = new_df["x_ball_land_dist"] / new_df["dist_ball_land"]




    # [10] player's distance from boundary lines
    
    new_df["dist_from_left_sl"] = 53.3 - new_df["y"]
    new_df["dist_from_right_sl"] = 53.3 - new_df["dist_from_left_sl"]

    new_df["dist_from_ez_bound"] = 120 - new_df["x"]
    new_df["dist_from_los"] = new_df["absolute_yardline_number"] - new_df["x"]
    



    # [11] compute changes in position (speed) and speed (accel) over intervals of 1, 5, 10 for Xs and Ys

    per_list = [1, 5, 10]
    max_n = max(per_list)

    keys = ["game_id", "play_id", "nfl_id"]

    # sort by time
    new_df = new_df.sort_values(keys + ["frame_id"])

    pos = new_df.groupby(keys).cumcount()

    xy_cols = new_df.filter(regex=r'^[xy]').columns.tolist()
    xy_cols.remove("x_anchor")
    xy_cols.remove("y_anchor")


    # speed
    for c in xy_cols:

        diffs = {}
        for k in range(1, max_n + 1):
            diffs[k] = new_df.groupby(keys)[c].diff(k)

        for n in per_list:
            new_name = f"{c}_delt{n}"

            offset = np.minimum(pos, n)

            out = pd.Series(np.nan, index=new_df.index)

            for k in range(1, n + 1):
                mask = offset == k
                out[mask] = diffs[k][mask]


            out[pos == 0] = 0.0

            new_df[new_name] = out


    pos = new_df.groupby(keys).cumcount()

    speed_cols = new_df.filter(regex="delt1$").columns.tolist()


    # acceleration
    for c in speed_cols:
        
        diffs = {}
        for k in range(1, max_n + 1):
           
            diffs[k] = new_df.groupby(keys)[c].diff(k)

        for n in per_list:
            new_name = f"{c}_accel{n}"

            
            offset = np.minimum(pos, n)

            
            out = pd.Series(np.nan, index=new_df.index)

            
            for k in range(1, n + 1):
                mask = offset == k
                
                out[mask] = diffs[k][mask] / float(k)

            
            out[pos == 0] = 0.0

            new_df[new_name] = out


    new_df = new_df.copy()





    # [12] estimate final time step based on the physics we know
    # includes displacement and curvature metrics

    keys = ["game_id", "play_id", "nfl_id"]

    new_df["max_frame_id"] = (
        new_df
        .groupby(keys)["frame_id"]
        .transform("max")
    )

    new_df["frames_from_final_pred"] = new_df["max_frame_id"] + new_df["num_frames_output"] - new_df["frame_id"]



    ntdf_cols = new_df.columns
    xy_cols_for_calc = ntdf_cols[
        ntdf_cols.str.match(r'^[xy]_') &
        ~ntdf_cols.str.contains("ball_land") &
        ntdf_cols.str.contains("cent")
    ].sort_values().tolist()
    keys_for_calc = [col[:-5] for col in xy_cols_for_calc]
    speed_cols_for_calc = new_df.filter(regex="delt5$").columns.sort_values().tolist()
    accel_cols_for_calc = new_df.filter(regex="accel5$").columns.sort_values().tolist()
    feattype_specific_physics = {k: [x, y, z] for k, x, y, z in zip(keys_for_calc, xy_cols_for_calc, speed_cols_for_calc, accel_cols_for_calc)}
    for key, value in feattype_specific_physics.items():
        new_colname = f"{key}_future_est"
        xy_col = value[0]
        speed_col = value[1]
        accel_col = value[2]
        new_df[new_colname] = new_df[xy_col] + new_df[speed_col] * new_df["frames_from_final_pred"] + 0.5 * new_df[accel_col] * new_df["frames_from_final_pred"]**2
    suffix = "_future_est"
    for key, value_list in feattype_specific_physics.items():
        value_list.append(f"{key}{suffix}")


    x_filt_cols = {k: v for k, v in feattype_specific_physics.items() if k.startswith("x")}
    x_filt_cols = {k[2:]: v for k, v in x_filt_cols.items()}
    y_filt_cols = {k: v for k, v in feattype_specific_physics.items() if k.startswith("y")}
    y_filt_cols = {k[2:]: v for k, v in y_filt_cols.items()}
    all_filt_keys = set(x_filt_cols) | set(y_filt_cols)

    all_filt_comb = {
        k: (x_filt_cols.get(k, []) + y_filt_cols.get(k, []))
        for k in all_filt_keys
    }
    all_filt_comb["focal"] = all_filt_comb.pop("")


    for key, value in all_filt_comb.items():

        x_val = value[0]
        x_speed = value[1]
        x_accel = value[2]
        x_future = value[3]
        y_val = value[4]
        y_speed = value[5]
        y_accel = value[6]
        y_future = value[7]

        # displacement from that estimated timestep from current spot
        disp_colname = f"{key}_future_est_disp"
        new_df[disp_colname] = np.sqrt(
            (new_df[x_future] - new_df[x_val])**2 +
            (new_df[y_future] - new_df[y_val])**2
        )

        # current curvature
        curv_colname = f"{key}_curvature"
        new_df[curv_colname] = np.abs(
            new_df[x_speed] * new_df[y_accel] - new_df[y_speed] * new_df[x_accel]
        ) / ((new_df[x_speed]**2 + new_df[y_speed]**2)**1.5).replace(0, np.nan)

        new_df[curv_colname] = new_df[curv_colname].fillna(0.0)

    return new_df, tmp_df

# %%
# Load in our training feats
for w in range(1,19):
    print(f"Loading train inputs Week {w}")
    if w == 1:
        train_df = pd.read_csv(f"/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_w0{w}.csv")
        train_df["week"] = w
    elif w < 10:
        df = pd.read_csv(f"/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_w0{w}.csv")
        df["week"] = w
        train_df = pd.concat([train_df, df], axis=0)
    else:
        df = pd.read_csv(f"/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_w{w}.csv")
        df["week"] = w
        train_df = pd.concat([train_df, df], axis=0)




# load in feats
new_train_df, tmp_train = feat_deriv(train_df)


# keep to unstandardize our Xs and Ys for submission
anchor_joiner_train = new_train_df[["nfl_id", "game_id", "play_id", "x_anchor", "y_anchor"]].drop_duplicates()
target_sides = train_df[train_df["player_to_predict"]==True].groupby(["game_id", "play_id"]).agg(target_side=("player_side", "min"))

# %%
# Load in our training Ys
for w in range(1,19):
    print(f"Loading train labels Week {w}")
    if w == 1:
        trainY_df = pd.read_csv(f"/kaggle/input/nfl-big-data-bowl-2026-prediction/train/output_2023_w0{w}.csv")
        trainY_df["week"] = w
    elif w < 10:
        df = pd.read_csv(f"/kaggle/input/nfl-big-data-bowl-2026-prediction/train/output_2023_w0{w}.csv")
        df["week"] = w
        trainY_df = pd.concat([trainY_df, df], axis=0)
    else:
        df = pd.read_csv(f"/kaggle/input/nfl-big-data-bowl-2026-prediction/train/output_2023_w{w}.csv")
        df["week"] = w
        trainY_df = pd.concat([trainY_df, df], axis=0)

# standardize side of field for the model
# agan, we'll unstandardize before submission
tmp_train_join = tmp_train[tmp_train["player_side"]=="Defense"]

new_trainY_df = trainY_df.merge(tmp_train_join, on = ["play_id", "game_id"], how = "left")
new_trainY_df["x"] = np.where(
    (new_trainY_df["vs_other"] == "right_side"), new_trainY_df["x"], 120 - new_trainY_df["x"])
new_trainY_df["y"] = np.where(
    (new_trainY_df["vs_other"] == "right_side"), new_trainY_df["y"], 53.3 - new_trainY_df["y"])
new_trainY_df = new_trainY_df.merge(target_sides, on = ["play_id", "game_id"], how = "left")

new_trainY_df = new_trainY_df.merge(anchor_joiner_train, on = ["nfl_id", "play_id", "game_id"], how = "inner")
new_trainY_df["x_cent"] = new_trainY_df["x"] - new_trainY_df["x_anchor"]
new_trainY_df["y_cent"] = new_trainY_df["y"] - new_trainY_df["y_anchor"]


# %%
##### Our model!


print("Kicking off TCN")

import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import SequentialLR, ConstantLR, CosineAnnealingLR




# [1] Prep stuff

# define our X and Y dfs
X_TRAIN = new_train_df.copy()
Y_TRAIN = new_trainY_df.copy()
#X_VAL   = new_test_df.copy()

# define our ID and timestep cols
ID_COLS   = ["game_id", "play_id", "nfl_id"]
TIME_COL  = "frame_id"

# our sequential features for this iteration
SEQ_FEATURE_COLS = [
    "x_cent", "y_cent", "s", "a",
    "dir_sin", "dir_cos",
    "o_sin", "o_cos",
    "dist_ball_land", "ball_land_sin_2player", "ball_land_cos_2player",
    "dist_targ_rec", "dir_rad_targ_rec_diff", 'cos_2player_targ_rec', 'sin_2player_targ_rec', "s_targ_rec", "a_targ_rec", "heading_comp2passer_abs",
    "dist_off_nn1", "dir_rad_off_nn1_diff", "s_off_nn1", "a_off_nn1", 'cos_2player_off_nn1', 'sin_2player_off_nn1',
    "dist_off_nn2", "dir_rad_off_nn2_diff", "s_off_nn2", "a_off_nn2", 'cos_2player_off_nn2', 'sin_2player_off_nn2',
    "dist_def_nn1", "dir_rad_def_nn1_diff", "s_def_nn1", "a_def_nn1", 'cos_2player_def_nn1', 'sin_2player_def_nn1',
    "dist_def_nn2", "dir_rad_def_nn2_diff", "s_def_nn2", "a_def_nn2", 'cos_2player_def_nn2', 'sin_2player_def_nn2',
    'cos_2player_passer', 'sin_2player_passer',
    'dist_from_los', 'dist_from_ez_bound',
    'x_delt1', 'x_delt5', 'x_delt10', 'y_delt1', 'y_delt5', 'y_delt10'
]

#submit_name = "train_predictions_def_cov_newtry.csv"


# static categorical cols
CAT_STATIC_COLS  = ["play_direction", "player_position", "player_side", "player_role"]

# static late fusion cols
NUM_STATIC_COLS  = ["absolute_yardline_number_2endzone"]

# do we wanna include timestep as feature
INCLUDE_NUM_FRAMES_IN_NUMERICS = True

# target cols
TARGET_COLS = ["x_cent", "y_cent"]
x_targ = TARGET_COLS[0]
y_targ = TARGET_COLS[1]


# architecture params
PAST_CAP   = 64 # how many time frames to look at
BATCH_SIZE = 128
NUM_WORKERS = 0
DROPOUT    = 0.2
CHANNELS   = (128, 128, 128, 128, 128, 128)
KERNEL     = 3
LR         = 3e-4
WEIGHT_DECAY = 5e-4
EPOCHS     = 60

CONVERT_ANGLES_TO_RAD = False

# function to convert degrees to rads if needed
def deg_to_rad_if_needed(series: pd.Series) -> pd.Series:
    v = series.to_numpy(dtype=np.float64)
    finite = np.isfinite(v)
    if finite.any():
        vmax, vmin = np.nanmax(v[finite]), np.nanmin(v[finite])
        if vmax > 2*math.pi or vmin < -2*math.pi:
            return pd.Series(np.deg2rad(v), index=series.index)
    return series

class SimpleLabelEncoder:
    def __init__(self):
        self.class_to_id = None
        self.vocab_size = 0
    def fit(self, series: pd.Series):
        classes = pd.Index(series.astype(str).unique())
        self.class_to_id = {c: i+1 for i, c in enumerate(classes)}
        self.vocab_size = len(classes) + 1
        return self
    def transform(self, series: pd.Series) -> np.ndarray:
        assert self.class_to_id is not None, "LabelEncoder not fit"
        return series.astype(str).map(self.class_to_id).fillna(0).astype(int).to_numpy()





# [2] TCN Architecture

# for padding
class Chomp1d(nn.Module):
    def __init__(self, chomp_size): 
        super().__init__(); self.chomp_size = chomp_size
    def forward(self, x): 
        return x[:, :, :-self.chomp_size].contiguous()

# temporal block
class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation) # conv layer
        self.chomp1 = Chomp1d(padding) # padding
        self.bn1 = nn.BatchNorm1d(out_channels) # regularization
        self.relu1 = nn.ReLU() # activation
        self.drop1 = nn.Dropout(dropout) # dropout

        # repeat once more

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = (nn.Conv1d(in_channels, out_channels, 1)
                           if in_channels != out_channels else None)
        self.relu = nn.ReLU()

    # define feedforward process
    def forward(self, x):
        out = self.drop1(self.relu1(self.bn1(self.chomp1(self.conv1(x)))))
        out = self.drop2(self.relu2(self.bn2(self.chomp2(self.conv2(out)))))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

# combine these blocks into a TCN
class TemporalConvNet(nn.Module):
    def __init__(self, in_channels, channels_per_layer, kernel_size=3, dropout=0.1):
        super().__init__()
        layers = []
        cprev  = in_channels
        for i, c in enumerate(channels_per_layer):
            layers.append(TemporalBlock(cprev, c, kernel_size, dilation=2**i, dropout=dropout))
            cprev = c
        self.network = nn.Sequential(*layers)
    def forward(self, x):
        return self.network(x)



# encode static vars into vectors for late fusion addition
class StaticEncoder(nn.Module):

    def __init__(self, vocab_sizes: dict, emb_dims: dict | None, numeric_dim: int, numeric_hidden: int = 64):
        """
        Inputs
        - vocab-sizes = size of the vars we're encoding
        - emb_dims = dimensionality of embedding vectors
        - numeric_dim = number of static numeric feats
        """
        super().__init__()
        self.cat_names = list(vocab_sizes.keys())
        self.embs = nn.ModuleDict()
        def default_emb_dim(V):
            return int(min(50, max(2, round(1.6 * (V ** 0.56)))))
        for name, V in vocab_sizes.items():
            D = (emb_dims[name] if emb_dims and name in emb_dims else default_emb_dim(V))
            self.embs[name] = nn.Embedding(V, D)
        self.cat_out_dim = sum(e.embedding_dim for e in self.embs.values())

        self.numeric_dim = int(numeric_dim)
        if self.numeric_dim > 0:
            self.num_mlp = nn.Sequential(
                nn.Linear(self.numeric_dim, numeric_hidden),
                nn.ReLU(),
                nn.Linear(numeric_hidden, numeric_hidden),
                nn.ReLU(),
            )
            self.num_out_dim = numeric_hidden
        else:
            self.num_mlp = None
            self.num_out_dim = 0

        self.out_dim = self.cat_out_dim + self.num_out_dim

    def forward(self, cats: dict[str, torch.Tensor], nums: torch.Tensor | None):
        cat_vecs = [self.embs[name](cats[name]) for name in self.cat_names] if self.cat_names else []
        cat_vec  = torch.cat(cat_vecs, dim=-1) if cat_vecs else None
        num_vec  = self.num_mlp(nums) if (self.num_mlp is not None and nums is not None) else None
        if cat_vec is not None and num_vec is not None: return torch.cat([cat_vec, num_vec], dim=-1)
        if cat_vec is not None: return cat_vec
        if num_vec is not None: return num_vec
        device = next(self.parameters()).device
        return torch.zeros((list(cats.values())[0].shape[0], 0), device=device)



# prediction in TCN
class TCNFutureXY_Cond(nn.Module):
    def __init__(self, feature_dim, t_future_max, channels_per_layer, kernel_size, dropout,
                 vocab_sizes, emb_dims, numeric_dim, static_hidden=64,
                 seq_mean_xy=None, seq_std_xy=None):
        super().__init__()
        self.t_future_max = int(t_future_max)

        # calls TCN architecture
        self.tcn = TemporalConvNet(feature_dim, channels_per_layer, kernel_size, dropout)
        c_last = channels_per_layer[-1]

        # includes static fusion
        self.static_enc = StaticEncoder(vocab_sizes, emb_dims, numeric_dim, numeric_hidden=static_hidden)
        s_dim = self.static_enc.out_dim
        self.head = nn.Sequential(
            nn.Linear(c_last + s_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, self.t_future_max * 2)  # outputs Δx, Δy
        )

        if seq_mean_xy is None or seq_std_xy is None:
            self.register_buffer("seq_mean_xy", torch.zeros(2))
            self.register_buffer("seq_std_xy",  torch.ones(2))
        else:
            self.register_buffer("seq_mean_xy", torch.as_tensor(seq_mean_xy, dtype=torch.float32))
            self.register_buffer("seq_std_xy",  torch.as_tensor(seq_std_xy,  dtype=torch.float32))

    def forward(self, x_seq, cats: dict[str, torch.Tensor], nums: torch.Tensor | None):
        # feed forward
        x = x_seq.transpose(1, 2)
        h = self.tcn(x)
        h_last = h[:, :, -1]

        # static late fusion
        s = self.static_enc(cats, nums)
        h_cat = torch.cat([h_last, s], dim=-1)

        # predict deltas
        deltas = self.head(h_cat).view(x_seq.size(0), self.t_future_max, 2)

        # normalize
        last_xy_norm = x_seq[:, -1, :2]
        last_xy_raw  = last_xy_norm * self.seq_std_xy + self.seq_mean_xy
        pred_xy = last_xy_raw.unsqueeze(1) + torch.cumsum(deltas, dim=1)
        return pred_xy




# [3] prep data as tensors


def _prep_df(x_df: pd.DataFrame, y_df: pd.DataFrame):
    # if we need to convert angles to rads
    if CONVERT_ANGLES_TO_RAD:
        if "dir" in x_df.columns: x_df["dir"] = deg_to_rad_if_needed(x_df["dir"])
        if "o"   in x_df.columns: x_df["o"]   = deg_to_rad_if_needed(x_df["o"])

    # validate columns
    req_x = set(ID_COLS + [TIME_COL] + SEQ_FEATURE_COLS + CAT_STATIC_COLS + NUM_STATIC_COLS + ["num_frames_output"])
    missing_x = [c for c in req_x if c not in x_df.columns]
    if missing_x:
        raise ValueError(f"X missing columns: {missing_x}")

    req_y = set(ID_COLS + [TIME_COL] + TARGET_COLS)
    missing_y = [c for c in req_y if c not in y_df.columns]
    if missing_y:
        raise ValueError(f"Y missing columns: {missing_y}")

    # keep only needed and sort vals
    x_df = x_df[list(req_x)].dropna().sort_values(ID_COLS + [TIME_COL], kind="mergesort").reset_index(drop=True)
    y_df = y_df[list(req_y)].dropna().sort_values(ID_COLS + [TIME_COL], kind="mergesort").reset_index(drop=True)
    return x_df, y_df

# build mappings for our groups of vars that are being transformed into tensors
def _build_group_maps(x_df: pd.DataFrame, y_df: pd.DataFrame):
    x_map, nf_map, cat_map, num_map = {}, {}, {}, {}
    for k, g in x_df.groupby(ID_COLS, sort=False, group_keys=False):
        g = g.sort_values(TIME_COL, kind="mergesort")
        x_map[k] = g[SEQ_FEATURE_COLS].to_numpy(dtype=np.float32)
        g0 = g.iloc[0]
        cat_map[k] = {name: str(g0[name]) for name in CAT_STATIC_COLS}
        nums = {name: float(g0[name]) for name in NUM_STATIC_COLS}
        if INCLUDE_NUM_FRAMES_IN_NUMERICS:
            nums["num_frames_output"] = float(g0["num_frames_output"])
        num_map[k] = nums
        nf_map[k]  = int(g0["num_frames_output"])

    y_map = {}
    for k, g in y_df.groupby(ID_COLS, sort=False, group_keys=False):
        g = g.sort_values(TIME_COL, kind="mergesort")
        y_map[k] = g[TARGET_COLS].to_numpy(dtype=np.float32)

    keys = sorted(set(x_map.keys()) & set(y_map.keys()))
    return x_map, y_map, cat_map, num_map, nf_map, keys

# categorical encoders being fit
def fit_cat_label_encoders(cat_map: dict, keys: list):
    encoders = {}
    for name in CAT_STATIC_COLS:
        ser = pd.Series([cat_map[k][name] for k in keys], dtype=str)
        encoders[name] = SimpleLabelEncoder().fit(ser)
    vocab_sizes = {name: encoders[name].vocab_size for name in CAT_STATIC_COLS}
    return encoders, vocab_sizes

# normalization for training data
def fit_normalization_on_train(x_map: dict, num_map: dict, keys: list):

    seqs = [x_map[k] for k in keys]
    X = np.concatenate(seqs, axis=0)  # (sum_Tx, F)
    seq_mean = X.mean(axis=0).astype(np.float32)
    seq_std  = X.std(axis=0).astype(np.float32)

    num_cols = NUM_STATIC_COLS + (["num_frames_output"] if INCLUDE_NUM_FRAMES_IN_NUMERICS else [])
    N = len(keys)
    num_mat = np.zeros((N, len(num_cols)), dtype=np.float32)
    for i, k in enumerate(keys):
        for j, c in enumerate(num_cols):
            num_mat[i, j] = float(num_map[k][c])
    num_mean = num_mat.mean(axis=0).astype(np.float32)
    num_std  = num_mat.std(axis=0).astype(np.float32)

    return {
        "seq_mean": seq_mean, "seq_std": seq_std,
        "num_cols": num_cols, "num_mean": num_mean, "num_std": num_std,
    }

def normalize_seq(arr: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (arr - mean) / np.clip(std, 1e-6, None)

def normalize_nums(vec: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (vec - mean) / np.clip(std, 1e-6, None)


# def function to find past number of vars for each var
# prep static cols as well
class XYVarSeqStaticDataset(Dataset):

    def __init__(self, x_map, y_map, cat_map, num_map, nf_map, keys,
                 encoders, norm, past_cap=PAST_CAP):
        super().__init__()
        self.keys = keys
        self.samples = []

        # encode categorical statics
        enc_cats = {}
        for name, enc in encoders.items():
            ser = pd.Series([cat_map[k][name] for k in keys], dtype=str)
            enc_cats[name] = enc.transform(ser)

        num_cols = norm["num_cols"]
        num_mean, num_std = norm["num_mean"], norm["num_std"]
        seq_mean, seq_std = norm["seq_mean"], norm["seq_std"]

        for i, k in enumerate(keys):
            x = x_map[k]
            y = y_map[k]
            if x.shape[0] == 0 or y.shape[0] == 0:
                continue
            Lp = min(int(past_cap), x.shape[0])
            x_past = normalize_seq(x[-Lp:, :].astype(np.float32), seq_mean, seq_std)

            num_vec = np.array([float(num_map[k][c]) for c in num_cols], dtype=np.float32)
            num_vec = normalize_nums(num_vec, num_mean, num_std)

            cats = {name: int(enc_cats[name][i]) for name in encoders.keys()}
            
            Lf = y.shape[0]
            len_fut_eff = min(int(nf_map[k]), Lf)

            self.samples.append({
                "x_past": x_past,
                "y_fut":  y.astype(np.float32),
                "cats":   cats,
                "nums":   num_vec,
                "len_fut": len_fut_eff,
                "key":    k,
            })

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = torch.from_numpy(s["x_past"]).float()
        y = torch.from_numpy(s["y_fut"]).float()
        return x, y, s["cats"], torch.from_numpy(s["nums"]).float(), s["len_fut"], s["key"]

# pad feats
def pad_collate(batch):

    xs, ys, cats_list, nums_list, len_fut_list, keys = zip(*batch)
    B = len(xs)

    # left padding past 
    past_lens = [x.shape[0] for x in xs]
    Tpast_max = max(past_lens)
    F = xs[0].shape[1]
    x_pad = xs[0].new_zeros((B, Tpast_max, F))
    for i, x in enumerate(xs):
        Lp = x.shape[0]
        x_pad[i, Tpast_max-Lp:Tpast_max] = x

    # right pad future
    fut_lens = [y.shape[0] for y in ys]
    Tfuture_max = max(fut_lens)
    y_pad  = ys[0].new_zeros((B, Tfuture_max, 2))
    y_mask = torch.zeros((B, Tfuture_max), dtype=torch.bool)
    len_fut = torch.tensor(len_fut_list, dtype=torch.long)
    for i, y in enumerate(ys):
        Lf = y.shape[0]
        y_pad[i, :Lf] = y
        L = min(Lf, int(len_fut[i]))
        if L > 0:
            y_mask[i, :L] = True

    # late fusion
    cat_names = list(cats_list[0].keys())
    cats = {name: torch.tensor([c[name] for c in cats_list], dtype=torch.long) for name in cat_names}
    nums = torch.stack(nums_list, dim=0)

    return x_pad, y_pad, y_mask, cats, nums, len_fut, list(keys), Tfuture_max


# function to load the training data using the above funcs
def build_train_loader(x_df, y_df):
    x_df, y_df = _prep_df(x_df, y_df)
    x_map, y_map, cat_map, num_map, nf_map, keys = _build_group_maps(x_df, y_df)
    encoders, vocab_sizes = fit_cat_label_encoders(cat_map, keys)
    norm = fit_normalization_on_train(x_map, num_map, keys)
    ds = XYVarSeqStaticDataset(x_map, y_map, cat_map, num_map, nf_map, keys, encoders, norm, past_cap=PAST_CAP)
    t_future_max = max(y_map[k].shape[0] for k in keys)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                        num_workers=NUM_WORKERS, collate_fn=pad_collate)
    info = {
        "n_train": len(ds),
        "feature_dim": len(SEQ_FEATURE_COLS),
        "t_future_max": t_future_max,
        "vocab_sizes": vocab_sizes,
        "norm": norm,
        "encoders": encoders,
    }
    return loader, info

# data loader for validation inference
def build_infer_loader(x_df, encoders, norm, past_cap=PAST_CAP):
    
    df = x_df.copy()
    if CONVERT_ANGLES_TO_RAD:
        if "dir" in df.columns: df["dir"] = deg_to_rad_if_needed(df["dir"])
        if "o"   in df.columns: df["o"]   = deg_to_rad_if_needed(df["o"])
    req_x = ID_COLS + [TIME_COL] + SEQ_FEATURE_COLS + CAT_STATIC_COLS + NUM_STATIC_COLS + ["num_frames_output"]
    df = df[req_x].dropna().sort_values(ID_COLS + [TIME_COL]).reset_index(drop=True)

    x_map, cat_map, num_map, nf_map, keys = {}, {}, {}, {}, []
    for k, g in df.groupby(ID_COLS, sort=False, group_keys=False):
        g = g.sort_values(TIME_COL)
        x_map[k] = g[SEQ_FEATURE_COLS].to_numpy(np.float32)
        g0 = g.iloc[0]
        cat_map[k] = {n: str(g0[n]) for n in CAT_STATIC_COLS}
        nums = {n: float(g0[n]) for n in NUM_STATIC_COLS}
        if INCLUDE_NUM_FRAMES_IN_NUMERICS:
            nums["num_frames_output"] = float(g0["num_frames_output"])
        num_map[k] = nums
        nf_map[k]  = int(g0["num_frames_output"])
        keys.append(k)

    class _InferDS(Dataset):
        def __init__(self):
            self.samples = []
            enc_cats = {}
            for name, enc in encoders.items():
                ser = pd.Series([cat_map[k][name] for k in keys], dtype=str)
                enc_cats[name] = enc.transform(ser)
            seq_mean, seq_std = norm["seq_mean"], norm["seq_std"]
            num_cols, num_mean, num_std = norm["num_cols"], norm["num_mean"], norm["num_std"]
            for i, k in enumerate(keys):
                x = x_map[k]; Lp = min(int(past_cap), x.shape[0])
                x_past = (x[-Lp:].astype(np.float32) - seq_mean) / np.clip(seq_std, 1e-6, None)
                num_vec = np.array([float(num_map[k][c]) for c in num_cols], np.float32)
                num_vec = (num_vec - num_mean) / np.clip(num_std, 1e-6, None)
                cats = {n: int(enc_cats[n][i]) for n in encoders.keys()}
                self.samples.append((torch.from_numpy(x_past).float(),
                                     cats,
                                     torch.from_numpy(num_vec).float(),
                                     int(nf_map[k]),
                                     k))
        def __len__(self): return len(self.samples)
        def __getitem__(self, i): return self.samples[i]

    def _collate(batch):
        xs, cats_list, nums_list, len_list, keys_list = zip(*batch)
        B = len(xs)
        past_lens = [x.shape[0] for x in xs]
        Tpast_max, F = max(past_lens), xs[0].shape[1]
        x_pad = xs[0].new_zeros((B, Tpast_max, F))
        for i, x in enumerate(xs):
            Lp = x.shape[0]
            x_pad[i, Tpast_max-Lp:Tpast_max] = x
        cat_names = cats_list[0].keys()
        cats = {n: torch.tensor([c[n] for c in cats_list], dtype=torch.long) for n in cat_names}
        nums = torch.stack(nums_list, 0)
        len_fut = torch.tensor(len_list, dtype=torch.long)
        return x_pad, cats, nums, len_fut, list(keys_list)

    ds = _InferDS()
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                      drop_last=False, num_workers=NUM_WORKERS, collate_fn=_collate)




# [4] more funcs for training

# evaluation criteria
def masked_mse(pred, target, mask):
    se = (pred - target).pow(2).sum(dim=-1)
    se = se * mask.float()
    return se.sum() / mask.sum().clamp_min(1)

# write predictions to csv to save
def write_preds_csv(infer_loader, model, device, out_path):
    model.eval()
    rows = []
    with torch.no_grad():
        for x_pad, cats, nums, len_fut, keys in infer_loader:
            x_pad = x_pad.to(device)
            cats  = {k: v.to(device) for k, v in cats.items()}
            nums  = nums.to(device)

            pred = model(x_pad, cats, nums).cpu().numpy()
            lens = len_fut.numpy()

            for i, key in enumerate(keys):
                game_id, play_id, nfl_id = key
                L = int(lens[i])
                for t in range(L):
                    rows.append({
                        "game_id": game_id,
                        "play_id": play_id,
                        "nfl_id":  nfl_id,
                        "step":    t+1,
                        "x":       float(pred[i, t, 0]),
                        "y":       float(pred[i, t, 1]),
                    })
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {out_path} with {len(rows)} rows")

    return pd.DataFrame(rows)






# [5] main function to call model

MODEL = None
ENCODERS = None
NORM = None
INIT_DONE = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# train model
def train_model_once(new_data):
    global MODEL, ENCODERS, NORM, INIT_DONE
    
    device = DEVICE

    if not INIT_DONE:
        print("Training model for the first time...")
        
        # load data and stuff
        train_loader, train_info = build_train_loader(X_TRAIN, Y_TRAIN)
        vocab_sizes = train_info["vocab_sizes"]
        encoders    = train_info["encoders"]
        norm        = train_info["norm"]
        feature_dim = train_info["feature_dim"]
        t_future_max_train = train_info["t_future_max"]
    
        # call model
        model = TCNFutureXY_Cond(
            feature_dim=feature_dim,
            t_future_max=t_future_max_train,
            channels_per_layer=CHANNELS,
            kernel_size=KERNEL,
            dropout=DROPOUT,
            vocab_sizes=vocab_sizes,
            emb_dims=None,
            numeric_dim=len(norm["num_cols"]),
            static_hidden=64,
            seq_mean_xy=norm["seq_mean"][:2],
            seq_std_xy=norm["seq_std"][:2],
        ).to(device)
    
        # optimizer to use
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        # learning rate scheduling
        scheduler1 = ConstantLR(opt, factor=1.0, total_iters=15)
        scheduler2 = CosineAnnealingLR(opt, T_max=16, eta_min=1e-6)
        scheduler = SequentialLR(opt, schedulers=[scheduler1, scheduler2], milestones=[25])
    
        # iterate over the epochs
        for epoch in range(1, EPOCHS+1):
            model.train()
            tot, n = 0.0, 0
            for x_pad, y_pad, y_mask, cats, nums, len_fut, keys, T_max in train_loader:
                x_pad = x_pad.to(device)
                y_pad = y_pad.to(device)
                y_mask = y_mask.to(device)
                cats = {k: v.to(device) for k, v in cats.items()}
                nums = nums.to(device)
    
                pred = model(x_pad, cats, nums)
                T = min(pred.size(1), y_pad.size(1))
                loss = masked_mse(pred[:, :T], y_pad[:, :T], y_mask[:, :T])
    
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
    
                bs = x_pad.size(0)
                tot += loss.item() * bs
                n   += bs
    
            print(f"Epoch {epoch:02d} | train MSE: {tot/max(n,1):.6f}")
    
        # evaluate and go to next scheduler step
        model.eval()
        scheduler.step()
        
        # store model globally
        MODEL = model
        ENCODERS = encoders
        NORM = norm
        INIT_DONE = True
        
        print("Model training complete!")
    else:
        print("Using previously trained model...")

    # global vars for inference on validation data
    val_infer_loader = build_infer_loader(new_data, ENCODERS, NORM)
    
    rows = []
    with torch.no_grad():
        for x_pad, cats, nums, len_fut, keys in val_infer_loader:
            x_pad = x_pad.to(device)
            cats  = {k: v.to(device) for k, v in cats.items()}
            nums  = nums.to(device)

            pred = MODEL(x_pad, cats, nums).cpu().numpy()
            lens = len_fut.numpy()

            for i, key in enumerate(keys):
                game_id, play_id, nfl_id = key
                L = int(lens[i])
                for t in range(L):
                    rows.append({
                        "game_id": game_id,
                        "play_id": play_id,
                        "nfl_id":  nfl_id,
                        "step":    t + 1,
                        "x":       float(pred[i, t, 0]),
                        "y":       float(pred[i, t, 1]),
                    })

    return pd.DataFrame(rows)

#if __name__ == "__main__":
#    main()


# %%
# Kaggle evaluation API

"""
The evaluation API requires that you set up a server which will respond to inference requests.
We have already defined the server; you just need write the predict function.
When we evaluate your submission on the hidden test set the client defined in `nfl_gateway` will run in a different container
with direct access to the hidden test set and hand off the data timestep by timestep.
Your code will always have access to the published copies of the copmetition files.
"""

import os

import pandas as pd
import polars as pl

import kaggle_evaluation.nfl_inference_server
from torch.optim.lr_scheduler import SequentialLR, ConstantLR, CosineAnnealingLR


def predict(test: pl.DataFrame, test_input: pl.DataFrame) -> pl.DataFrame | pd.DataFrame:

    # polars to pandas
    test_input_df = test_input.to_pandas()
    test_df = test.to_pandas()
    
    print(f"test shape: {test_df.shape}, columns: {test_df.columns.tolist()}")
    print(f"test_input shape: {test_input_df.shape}")
    
    # derive feats
    new_test_df, tmp_test = feat_deriv(test_input_df)
    
    # players to predict filter
    model_input_df = new_test_df[new_test_df["player_to_predict"] == True].copy()
    
    print(f"model_input shape: {model_input_df.shape}")
    
    # run model inference
    model_preds = train_model_once(model_input_df)
    
    print(f"model_preds shape: {model_preds.shape}, columns: {model_preds.columns.tolist()}")

    # anchor coordinates
    anchor_joiner_test = new_test_df[
        ["nfl_id", "game_id", "play_id", "x_anchor", "y_anchor"]
    ].drop_duplicates()
    
    # merge original Xs and Ys so we can later unstandardize before submission
    test_preds = model_preds.merge(
        anchor_joiner_test,
        on=["nfl_id", "play_id", "game_id"], 
        how="left"
    )
    
    print(f"test_preds after anchor merge: {test_preds.shape}, nulls: {test_preds[['x_anchor', 'y_anchor']].isna().sum().sum()}")
    
    # fill missing vals
    test_preds["x_anchor"] = test_preds["x_anchor"].fillna(0)
    test_preds["y_anchor"] = test_preds["y_anchor"].fillna(0)
    
    test_preds["x"] = test_preds["x"] + test_preds["x_anchor"]
    test_preds["y"] = test_preds["y"] + test_preds["y_anchor"]
    
    # unstandardize vals
    tmp_test_join = tmp_test[tmp_test["player_side"] == "Defense"][
        ["play_id", "game_id", "vs_other"]
    ].drop_duplicates()
    
    print(f"tmp_test_join shape: {tmp_test_join.shape}")
    
    new_test_preds = test_preds.merge(
        tmp_test_join, 
        on=["play_id", "game_id"], 
        how="left"
    )
    
    print(f"new_test_preds after orientation merge: {new_test_preds.shape}, vs_other nulls: {new_test_preds['vs_other'].isna().sum()}")
    
    new_test_preds["vs_other"] = new_test_preds["vs_other"].fillna("right_side")
    
    new_test_preds["x"] = np.where(
        (new_test_preds["vs_other"] == "right_side"), 
        new_test_preds["x"], 
        120 - new_test_preds["x"]
    )
    new_test_preds["y"] = np.where(
        (new_test_preds["vs_other"] == "right_side"), 
        new_test_preds["y"], 
        53.3 - new_test_preds["y"]
    )
    
    print(f"After orientation correction - x range: [{new_test_preds['x'].min():.2f}, {new_test_preds['x'].max():.2f}], y range: [{new_test_preds['y'].min():.2f}, {new_test_preds['y'].max():.2f}]")
    
    # map preds to test data for submission
    new_test_preds = new_test_preds.rename(columns={'step': 'frame_id'})
    
    print(f"Merging predictions - test shape: {test_df.shape}, predictions shape: {new_test_preds.shape}")
    print(f"Test frame_id range: {test_df['frame_id'].min()} to {test_df['frame_id'].max()}")
    print(f"Prediction frame_id range: {new_test_preds['frame_id'].min()} to {new_test_preds['frame_id'].max()}")
    
    # merge
    final_submit = test_df.merge(
        new_test_preds[["game_id", "play_id", "nfl_id", "frame_id", "x", "y"]],
        on=["game_id", "play_id", "nfl_id", "frame_id"],
        how="left"
    )
    
    print(f"After merge - final_submit shape: {final_submit.shape}")
    
    # handle missing
    n_missing = final_submit[["x", "y"]].isna().sum().sum()
    n_total = len(final_submit) * 2
    pct_missing = (n_missing / n_total * 100) if n_total > 0 else 0
    
    if n_missing > 0:
        print(f"WARNING: {n_missing}/{n_total} values missing ({pct_missing:.1f}%)")
        print(f"   Missing predictions for {final_submit[['x', 'y']].isna().any(axis=1).sum()} / {len(final_submit)} rows")
        print(f"   Sample missing rows:")
        print(final_submit[final_submit['x'].isna()][['game_id', 'play_id', 'nfl_id', 'frame_id']].head(3))
        # Fill with field center as fallback
        final_submit["x"] = final_submit["x"].fillna(60.0)
        final_submit["y"] = final_submit["y"].fillna(26.65)
    else:
        print(f"All {len(final_submit)} predictions successfully merged - no filling needed!")
    
    # 11) Clip to field boundaries
    final_submit["x"] = final_submit["x"].clip(0, 120)
    final_submit["y"] = final_submit["y"].clip(0, 53.3)
    
    # 12) Return ONLY [x, y] in the exact order of test_df
    result = final_submit[["x", "y"]].copy()
    result.index = test_df.index
    
    print(f"Final output shape: {result.shape}")
    print(f"X range: [{result['x'].min():.2f}, {result['x'].max():.2f}], mean: {result['x'].mean():.2f}")
    print(f"Y range: [{result['y'].min():.2f}, {result['y'].max():.2f}], mean: {result['y'].mean():.2f}")
    print(f"Sample predictions:\n{result.head(10)}")
    
    return pl.from_pandas(result)





#result=predict(train_df, train_df)
# When your notebook is run on the hidden test set, inference_server.serve must be called within 10 minutes of the notebook starting
# or the gateway will throw an error. If you need more than 15 minutes to load your model you can do so during the very
# first `predict` call, which does not have the usual 5 minute response deadline.
inference_server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)


if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(('/kaggle/input/nfl-big-data-bowl-2026-prediction/',))


