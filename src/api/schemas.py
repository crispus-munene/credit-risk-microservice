from pydantic import BaseModel, Field

class SBAResponse(BaseModel):
    State: str = Field(..., description="The state where the loan was issued.")
    BankState: str = Field(..., description="The state where the bank is located.")
    Term: int = Field(..., description="The loan term in months.")
    NoEmp: int = Field(..., description="Number of employees at the business.")
    CreateJob: int = Field(..., description="Number of jobs created by the loan.")
    RetainedJob: int = Field(..., description="Number of jobs retained by the loan.")
    UrbanRural: int = Field(..., description="1 if the area is urban, 2 if rural, 0 if unknown.")
    RevLineCr: int = Field(..., description="Whether the loan has a revolving line of credit (1 for yes, 0 for no).")
    LowDoc: int = Field(..., description="Whether the loan was processed under a LowDoc program (1 for yes, 0 for no).")
    Industry: str = Field(..., description="Industry classification (e.g., 'Retail Trade').")
    IsFranchise: int = Field(..., description="1 if the business is a franchise, 0 otherwise.")
    NewBusiness: int = Field(..., description="1 if the loan is for a new business, 0 otherwise.")
    DaysToDisbursement: int = Field(..., description="Days between loan approval and disbursement.")
    DisbursementFY: int = Field(..., description="Fiscal year when the loan was disbursed.")
    GrAppv_log: float = Field(..., description="Log-transformed approved loan amount (Gross Approval).")


class PredictionResponse(BaseModel):
    prediction: str
    prediction_id: int
    probabilities: dict
    confidence: float