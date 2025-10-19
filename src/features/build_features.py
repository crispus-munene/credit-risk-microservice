import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def build_features(df: pd.DataFrame)-> pd.DataFrame:
    df= df.copy()

    #Drop irrelevant columns
    df.dropna(subset= ['Name', 'City', 'State', 'BankState', 'NewExist','RevLineCr', 'LowDoc', 'DisbursementDate', 'MIS_Status'], inplace=True)

    #Convert monetary columns to float
    mon_cols= ['DisbursementGross', 'BalanceGross', 'ChgOffPrinGr', 'GrAppv', 'SBA_Appv']
    for col in mon_cols:
        df[col]= df[col].str.replace(r'[\$,]', '', regex=True).astype(float)

    #ApprovalFY to an int column
    df['ApprovalFY']= df['ApprovalFY'].apply(approval_clean).astype('int64')

    #Convert cols to appropriate data types
    df = df.astype({'Zip': 'str', 'NewExist': 'int64', 'UrbanRural': 'str', 'DisbursementGross': 'float', 'BalanceGross': 'float',
                          'ChgOffPrinGr': 'float', 'GrAppv': 'float', 'SBA_Appv': 'float'})
    
    df['Industry']= df['NAICS'].astype('str').apply(lambda x: x[:2])

    df['Industry'] = df['Industry'].map({
        '11': 'Agriculture, Forestry, Fishing and Hunting',
        '21': 'Mining, Quarrying, Oil and Gas Extraction',
        '22': 'Utilities',
        '23': 'Construction',
        '31': 'Manufacturing', '32': 'Manufacturing', '33': 'Manufacturing',
        '42': 'Wholesale Trade',
        '44': 'Retail Trade', '45': 'Retail Trade',
        '48': 'Transportation and Warehousing', '49': 'Transportation and Warehousing',
        '51': 'Information',
        '52': 'Finance and Insurance',
        '53': 'Real Estate and Rental and Leasing',
        '54': 'Professional, Scientific, and Technical Services',
        '55': 'Management of Companies and Enterprises',
        '56': 'Administrative and Support and Waste Management and Remediation Services',
        '61': 'Educational Services',
        '62': 'Health Care and Social Assistance',
        '71': 'Arts, Entertainment, and Recreation',
        '72': 'Accommodation and Food Services',
        '81': 'Other Services (except Public Administration)',
        '92': 'Public Administration'
    })
    df.dropna(subset=['Industry'], inplace=True)

    df.loc[(df['FranchiseCode'] <=1), 'IsFranchise']= 0
    df.loc[(df['FranchiseCode'] >1), 'IsFranchise']= 1

    df= df[(df['NewExist'] == 1) | (df['NewExist'] == 2)]

    # Create NewBusiness field where 0 = Existing business and 1 = New business; based on NewExist field
    df.loc[(df['NewExist'] == 1), 'NewBusiness'] = 0
    df.loc[(df['NewExist'] == 2), 'NewBusiness'] = 1

    # Remove records where RevLineCr != 'Y' or 'N' and LowDoc != 'Y' or 'N'
    df = df[(df['RevLineCr'] == 'Y') | (df['RevLineCr'] == 'N')]
    df = df[(df['LowDoc'] == 'Y') | (df['LowDoc'] == 'N')]

    # RevLineCr and LowDoc: 0 = No, 1 = Yes
    df['RevLineCr'] = np.where(df['RevLineCr'] == 'N', 0, 1)
    df['LowDoc'] = np.where(df['LowDoc'] == 'N', 0, 1)

    #Target variable creation
    df['charged_off']= (df['MIS_Status'] == 'CHGOFF').apply(np.uint8)
    df.drop('MIS_Status', axis=1, inplace=True)

    #Convert dates to datetime functions
    df['ApprovalDate'] = pd.to_datetime(df['ApprovalDate'], format='%d-%b-%y')
    df['DisbursementDate'] = pd.to_datetime(df['DisbursementDate'], format='%d-%b-%y')

    #Feature engineering- Loan processing speed may indicate risk
    df['DaysToDisbursement']= df['DisbursementDate'] - df['ApprovalDate']
    df['DaysToDisbursement']= df['DaysToDisbursement'].dt.days

    df['DisbursementFY'] = df['DisbursementDate'].map(lambda x: x.year)

    #Converting to relevant data types
    df = df.astype({'IsFranchise': 'int64', 'NewBusiness': 'int64', 'UrbanRural': 'int64'})

    #Dropping irrelevant features
    df.drop(columns=['LoanNr_ChkDgt', 'Name', 'City', 'Zip', 'Bank', 'NAICS', 'ApprovalDate', 'NewExist', 'FranchiseCode',
                      'ChgOffDate', 'DisbursementDate', 'BalanceGross', 'ChgOffPrinGr', 'SBA_Appv'], axis=1, inplace=True)
    

    #Capping term at 360 months
    df['Term']= df['Term'].clip(upper=360)

    #NoEmp to 1000
    df['NoEmp']= df['NoEmp'].clip(upper=1000)

    #Create & RetainedJob capping
    df['CreateJob']= df['CreateJob'].clip(upper=500)
    df['RetainedJob']= df['RetainedJob'].clip(upper=500)

    #DaysToDisbursement: cap negative values, and set max to 10 years
    df['DaysToDisbursement']= df['DaysToDisbursement'].clip(lower=0, upper=3650)

    #Log Transforming to reduce skewness
    for col in ['DisbursementGross', 'GrAppv']:
        df[col+'_log']= np.log1p(df[col])
    df.drop(['DisbursementGross', 'GrAppv'], axis=1, inplace=True)

    #Capping DisbursementFY to 2020
    df['DisbursementFY']= df['DisbursementFY'].clip(upper=2020)

    #Drop Highly correlated features
    df.drop(['DisbursementGross_log', 'ApprovalFY'], axis=1, inplace=True)

    return df

def train_test_split_data(df: pd.DataFrame):
    train, test= train_test_split(df, test_size=0.3, random_state=42)
    print(f'Final train data shape: {train.shape}')
    print(f'Final test data shape: {test.shape}')

    #Save to csv files
    train.to_csv('data/interim/train.csv', index=False)
    test.to_csv('data/interim/test.csv', index=False)

    return train, test


def approval_clean(x):
    if isinstance(x, str):
        return x.replace('A', '')
    return x