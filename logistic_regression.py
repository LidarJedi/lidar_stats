import pandas as pd
import statsmodels.formula.api as smf

#   filtering based on classification noise and return type
def filter_returns (df, columns  = ["water", "NumberOfReturns", "intensity_norm", "relative_ele", "return_type"]):
    #   removes low and high noise
    df = df.loc[~df["Classification"].isin([7,18])]
    #   removes NA values from landcover and relative elevation columns
    df = df.dropna(subset = ["landcover", "relative_ele"])
    #   selects the last and single returns and calls first all last not single into a return_type column
    df = df.loc[(df["NumberOfReturns"]==1)|(df["NumberOfReturns"] == df["ReturnNumber"])]
    df["return_type"] = "last_not_single"
    #   selects the remaining single returns from return_type and re-names to single
    df.loc[df["NumberOfReturns"] == 1, "return_type"] = "single"
    #   creates column water and ascribes 1 to all
    df["water"] = 1
    #   re-labels all other land rows as 0 
    df.loc[df["landcover"] == "land", "water"] = 0
    #   normalizing the intensity values into intensity_norm column
    df["intensity_norm"] = (df["Intensity"] - df["Intensity"].min()) / (df["Intensity"].max() - df["Intensity"].min())
    return df[columns]

#   hard coded file path for csv location 
fn_7759_train = r"lidar_export_as_csv_filepath_7759.csv" 
fn_7859_train = r"lidar_export_as_csv_filepath_7859.csv" 
fn_8157_train = r"lidar_export_as_csv_filepath_8157.csv"  
fn_8158_train = r"lidar_export_as_csv_filepath_8158.csv" 

#   read in csv as a dataframe def
df_7759_train = filter_returns(pd.read_csv(fn_7759_train, low_memory = False))
df_7859_train = filter_returns(pd.read_csv(fn_7859_train, low_memory = False))
df_8157_train = filter_returns(pd.read_csv(fn_8157_train, low_memory = False))
df_8158_train = filter_returns(pd.read_csv(fn_8158_train, low_memory = False))

#   definition for loop of dataframes
dataframes = {
    "7759":df_7759_train, 
    "7859":df_7859_train, 
    "8157":df_8157_train, 
    "8158":df_8158_train
    }

#   definition for loop of return_type
returnplace = ["single", "last_not_single"]

# print(df_7759_train["landcover"].unique())

# print(df_7759_train.head())

#   nested for loop that takes each dataframe and runs the stats of logistic regression
for tile, df in dataframes.items():
    for rp in returnplace:
        filtered_df = df.loc[df["return_type"] == rp]
        model = smf.logit("water ~ intensity_norm + relative_ele", data = filtered_df)
        result = model.fit()
        print("Observations:", len(filtered_df))
        print("Tile:", tile)
        print("Return Type:", rp)
        print(result.summary())
