# ML/features/engineering.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from typing import List, Tuple, Dict, Any
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ML.config.feature_config import FeatureConfig

class FeatureEngineer:
    """Advanced feature engineering for logistics data"""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.feature_names = {}
        self.config = FeatureConfig()
        
    def engineer_shipment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create advanced features for shipment data"""
        df = df.copy()
        
        print("🔧 Engineering shipment features...")
        
        # Density and efficiency metrics
        df['WeightVolumeDensity'] = df['TotalWeight'] / (df['TotalVolume'] + 1e-6)
        df['ValuePerWeight'] = df['ShipmentValue'] / (df['TotalWeight'] + 1e-6)
        df['ValuePerPackage'] = df['ShipmentValue'] / (df['TotalPackages'] + 1e-6)
        df['PackageDensity'] = df['TotalPackages'] / (df['TotalVolume'] + 1e-6)
        
        # Shipment complexity metrics
        df['ShipmentComplexity'] = (df['TotalPackages'] * df['WeightVolumeDensity']) / (df['ShipmentValue'] + 1e-6)
        df['LogisticEfficiency'] = df['ShipmentValue'] / (df['TotalWeight'] + df['TotalVolume'] + 1e-6)
        
        # Time-based features
        if 'ShipmentDate' in df.columns:
            df['ShipmentDate'] = pd.to_datetime(df['ShipmentDate'], errors='coerce')
            df['Month'] = df['ShipmentDate'].dt.month
            df['Quarter'] = df['ShipmentDate'].dt.quarter
            df['DayOfWeek'] = df['ShipmentDate'].dt.dayofweek
            df['Year'] = df['ShipmentDate'].dt.year
            df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)
            df['DayOfMonth'] = df['ShipmentDate'].dt.day
            df['WeekOfYear'] = df['ShipmentDate'].dt.isocalendar().week
            
            # Cyclical encoding for temporal features
            df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
            df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
            df['DayOfWeek_sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
            df['DayOfWeek_cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
            
            # Seasonal indicators
            df['IsPeakSeason'] = df['Month'].isin([11, 12, 1]).astype(int)  # Holiday season
            df['IsLowSeason'] = df['Month'].isin([2, 8]).astype(int)  # Typically slower months
        
        # Delivery performance features
        if all(col in df.columns for col in ['PlannedArrivalDate', 'ActualArrivalDate']):
            df['PlannedDuration'] = (df['PlannedArrivalDate'] - df['ShipmentDate']).dt.days
            df['ActualDuration'] = (df['ActualArrivalDate'] - df['ShipmentDate']).dt.days
            df['DurationVariance'] = df['ActualDuration'] - df['PlannedDuration']
            
            # Performance categories
            df['DeliveryPerformance'] = pd.cut(
                df['DeliveryVariance'], 
                bins=[-np.inf, -2, 0, 2, np.inf], 
                labels=['Early', 'OnTime', 'SlightDelay', 'LateDelay']
            )
        
        # Business intelligence features
        df['ShipmentSizeCategory'] = pd.cut(
            df['TotalWeight'], 
            bins=3, 
            labels=['Small', 'Medium', 'Large']
        )
        df['ValueCategory'] = pd.cut(
            df['ShipmentValue'], 
            bins=4, 
            labels=['Low', 'Medium', 'High', 'Premium']
        )
        
        # Route complexity (simplified)
        if all(col in df.columns for col in ['OriginLocationKey', 'DestinationLocationKey']):
            df['IsLocalRoute'] = (df['OriginLocationKey'] == df['DestinationLocationKey']).astype(int)
            df['RouteComplexity'] = abs(df['OriginLocationKey'] - df['DestinationLocationKey'])
        
        print(f"✅ Created {len(df.columns) - len(df.select_dtypes(include=['datetime64']).columns)} features")
        return df
    
    def engineer_invoice_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create advanced features for invoice data"""
        df = df.copy()
        
        print("🔧 Engineering invoice features...")
        
        # Financial metrics
        if all(col in df.columns for col in ['TaxAmount', 'NetAmount']):
            df['TaxRate'] = df['TaxAmount'] / (df['NetAmount'] + 1e-6)
            df['TaxRate'] = df['TaxRate'].clip(0, 1)  # Cap at 100%
        
        if all(col in df.columns for col in ['NetAmount', 'TotalAmount']):
            df['ProfitMargin'] = (df['NetAmount'] - df['TotalAmount']) / (df['NetAmount'] + 1e-6)
        
        # Amount ratios and relationships
        df['NetToTotalRatio'] = df['NetAmount'] / (df['TotalAmount'] + 1e-6)
        df['TaxToNetRatio'] = df['TaxAmount'] / (df['NetAmount'] + 1e-6)
        
        # Time-based features
        if 'InvoiceDate' in df.columns:
            df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
            df['Month'] = df['InvoiceDate'].dt.month
            df['Quarter'] = df['InvoiceDate'].dt.quarter
            df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
            df['Year'] = df['InvoiceDate'].dt.year
            df['IsMonthEnd'] = (df['InvoiceDate'].dt.day > 25).astype(int)
            df['IsQuarterEnd'] = df['InvoiceDate'].dt.month.isin([3, 6, 9, 12]).astype(int)
            df['IsYearEnd'] = (df['InvoiceDate'].dt.month == 12).astype(int)
            
            # Cyclical encoding
            df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
            df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
            df['Quarter_sin'] = np.sin(2 * np.pi * df['Quarter'] / 4)
            df['Quarter_cos'] = np.cos(2 * np.pi * df['Quarter'] / 4)
        
        # Payment features
        if all(col in df.columns for col in ['InvoiceDate', 'PaymentDueDate']):
            df['PaymentPeriod'] = (df['PaymentDueDate'] - df['InvoiceDate']).dt.days
            df['IsOverdue'] = (pd.Timestamp.now() > df['PaymentDueDate']).astype(int)
            df['DaysToPayment'] = (df['PaymentDueDate'] - pd.Timestamp.now()).dt.days
            df['PaymentUrgency'] = pd.cut(
                df['DaysToPayment'], 
                bins=[-np.inf, 0, 7, 30, np.inf], 
                labels=['Overdue', 'Urgent', 'Soon', 'Normal']
            )
        
        # Business categorization
        df['AmountCategory'] = pd.cut(
            df['NetAmount'], 
            bins=5, 
            labels=['XS', 'S', 'M', 'L', 'XL']
        )
        
        # Customer behavior features (if CustomerKey available)
        if 'CustomerKey' in df.columns:
            customer_stats = df.groupby('CustomerKey')['NetAmount'].agg(['mean', 'std', 'count'])
            customer_stats.columns = ['CustomerAvgAmount', 'CustomerAmountStd', 'CustomerInvoiceCount']
            df = df.merge(customer_stats, on='CustomerKey', how='left')
            
            # Customer spending pattern
            df['IsAboveAvgSpending'] = (df['NetAmount'] > df['CustomerAvgAmount']).astype(int)
            df['SpendingDeviation'] = (df['NetAmount'] - df['CustomerAvgAmount']) / (df['CustomerAmountStd'] + 1e-6)
        
        print(f"✅ Created {len(df.columns) - len(df.select_dtypes(include=['datetime64']).columns)} features")
        return df
    
    def create_interaction_features(self, df: pd.DataFrame, 
                                  feature_pairs: List[Tuple[str, str]]) -> pd.DataFrame:
        """Create interaction features between specified feature pairs"""
        df = df.copy()
        
        for feat1, feat2 in feature_pairs:
            if feat1 in df.columns and feat2 in df.columns:
                # Multiplicative interaction
                df[f"{feat1}_x_{feat2}"] = df[feat1] * df[feat2]
                
                # Ratio interaction (if non-zero denominator)
                non_zero_mask = df[feat2] != 0
                df[f"{feat1}_div_{feat2}"] = 0.0
                df.loc[non_zero_mask, f"{feat1}_div_{feat2}"] = (
                    df.loc[non_zero_mask, feat1] / df.loc[non_zero_mask, feat2]
                )
        
        return df
    
    def create_aggregated_features(self, df: pd.DataFrame, 
                                 group_col: str, 
                                 agg_cols: List[str],
                                 agg_funcs: List[str] = ['mean', 'std', 'min', 'max']) -> pd.DataFrame:
        """Create aggregated features based on grouping"""
        df = df.copy()
        
        if group_col not in df.columns:
            return df
        
        for agg_col in agg_cols:
            if agg_col not in df.columns:
                continue
                
            for func in agg_funcs:
                agg_values = df.groupby(group_col)[agg_col].transform(func)
                df[f"{group_col}_{agg_col}_{func}"] = agg_values
        
        return df