# ML/models/clustering/customer_segmentation.py

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from typing import Dict, Tuple, List,Any
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from ML.config.model_config import ModelConfig

class AdvancedCustomerSegmentation:
    """Enhanced customer segmentation with multiple algorithms"""
    
    def __init__(self, config: ModelConfig = None):
        self.config = config or ModelConfig()
        self.scaler = StandardScaler()
        self.cluster_models = {}
        self.segment_profiles = {}
    
    def compute_enhanced_rfm(self, invoices_df: pd.DataFrame, 
                           snapshot_date: pd.Timestamp = None) -> pd.DataFrame:
        """Enhanced RFM calculation with additional business metrics"""
        
        if snapshot_date is None:
            snapshot_date = pd.Timestamp.now()
        
        df = invoices_df.copy()
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
        
        if 'CustomerKey' not in df.columns:
            print("❌ CustomerKey not found in invoices")
            return None
        
        print("🧮 Computing enhanced RFM metrics...")
        
        # Basic RFM calculation
        rfm = df.groupby('CustomerKey').agg({
            'InvoiceDate': lambda x: (snapshot_date - x.max()).days if x.notna().any() else 9999,
            'InvoiceID': 'nunique',
            'NetAmount': ['sum', 'mean', 'std']
        })
        
        # Flatten columns
        rfm.columns = ['Recency', 'Frequency', 'Monetary_sum', 'Monetary_mean', 'Monetary_std']
        rfm['Monetary'] = rfm['Monetary_sum']
        rfm['Monetary_std'] = rfm['Monetary_std'].fillna(0)
        
        # Additional customer metrics
        customer_details = df.groupby('CustomerKey').agg({
            'InvoiceDate': ['min', 'max'],
            'PaymentStatus': lambda x: (x == 1).mean() if len(x) > 0 else 0,  # Payment rate
            'TotalAmount': 'sum',
            'TaxAmount': 'mean'
        })
        
        customer_details.columns = ['FirstPurchase', 'LastPurchase', 'PaymentRate', 'TotalSpent', 'AvgTaxAmount']
        
        # Customer lifetime and behavior metrics
        customer_details['CustomerLifetime'] = (customer_details['LastPurchase'] - 
                                              customer_details['FirstPurchase']).dt.days
        customer_details['AvgOrderValue'] = customer_details['TotalSpent'] / rfm['Frequency']
        customer_details['PurchaseVelocity'] = rfm['Frequency'] / (customer_details['CustomerLifetime'] + 1)
        
        # Customer loyalty indicators
        customer_details['IsLoyalCustomer'] = (
            (customer_details['CustomerLifetime'] > 90) & 
            (rfm['Frequency'] > 3) & 
            (customer_details['PaymentRate'] > 0.8)
        ).astype(int)
        
        # Combine all metrics
        enhanced_rfm = rfm.join(customer_details)
        enhanced_rfm = enhanced_rfm.fillna(0)
        
        # Enhanced RFM scoring (quintiles for better granularity)
        enhanced_rfm['R_score'] = pd.qcut(enhanced_rfm['Recency'].rank(method='first'), 
                                         q=5, labels=[5,4,3,2,1]).astype(int)
        enhanced_rfm['F_score'] = pd.qcut(enhanced_rfm['Frequency'].rank(method='first'), 
                                         q=5, labels=[1,2,3,4,5]).astype(int)
        enhanced_rfm['M_score'] = pd.qcut(enhanced_rfm['Monetary'].rank(method='first'), 
                                         q=5, labels=[1,2,3,4,5]).astype(int)
        
        # Composite scores
        enhanced_rfm['RFM_Score'] = enhanced_rfm['R_score']*100 + enhanced_rfm['F_score']*10 + enhanced_rfm['M_score']
        enhanced_rfm['CustomerValue'] = (enhanced_rfm['F_score'] * enhanced_rfm['M_score'] * 
                                       enhanced_rfm['PaymentRate'])
        
        print(f"✅ Enhanced RFM computed for {len(enhanced_rfm)} customers")
        return enhanced_rfm.reset_index()
    
    def optimal_clustering(self, data: pd.DataFrame, 
                         features: List[str], max_clusters: int = 10) -> Tuple[Dict, int]:
        """Find optimal number of clusters using multiple metrics"""
        
        X = data[features].fillna(0)
        X_scaled = self.scaler.fit_transform(X)
        
        cluster_metrics = {}
        
        print(f"🔍 Testing {max_clusters-1} cluster configurations...")
        
        for k in range(2, max_clusters + 1):
            try:
                # KMeans
                kmeans = KMeans(n_clusters=k, random_state=self.config.RANDOM_STATE, n_init=10)
                labels = kmeans.fit_predict(X_scaled)
                
                # Calculate metrics
                silhouette = silhouette_score(X_scaled, labels)
                calinski = calinski_harabasz_score(X_scaled, labels)
                inertia = kmeans.inertia_
                
                # Additional metrics
                unique_labels = len(np.unique(labels))
                cluster_sizes = pd.Series(labels).value_counts()
                min_cluster_size = cluster_sizes.min()
                max_cluster_size = cluster_sizes.max()
                cluster_balance = min_cluster_size / max_cluster_size
                
                cluster_metrics[k] = {
                    'silhouette_score': silhouette,
                    'calinski_harabasz': calinski,
                    'inertia': inertia,
                    'cluster_balance': cluster_balance,
                    'min_cluster_size': min_cluster_size,
                    'model': kmeans
                }
                
                print(f"  K={k}: Silhouette={silhouette:.3f}, Balance={cluster_balance:.3f}")
                
            except Exception as e:
                print(f"  ❌ K={k} failed: {e}")
                continue
        
        if not cluster_metrics:
            raise ValueError("No clustering configurations succeeded")
        
        # Find optimal k using weighted score
        def weighted_score(metrics):
            return (0.6 * metrics['silhouette_score'] + 
                   0.3 * metrics['cluster_balance'] + 
                   0.1 * (metrics['min_cluster_size'] / len(data)))
        
        optimal_k = max(cluster_metrics.keys(), 
                       key=lambda k: weighted_score(cluster_metrics[k]))
        
        best_silhouette = cluster_metrics[optimal_k]['silhouette_score']
        best_balance = cluster_metrics[optimal_k]['cluster_balance']
        
        print(f"🎯 Optimal clusters: {optimal_k}")
        print(f"   Silhouette Score: {best_silhouette:.3f}")
        print(f"   Cluster Balance: {best_balance:.3f}")
        
        return cluster_metrics, optimal_k
    
    def advanced_segmentation(self, rfm_data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Advanced customer segmentation with multiple algorithms"""
        
        print("🎯 Running advanced customer segmentation...")
        
        # Features for clustering
        clustering_features = ['Recency', 'Frequency', 'Monetary', 'CustomerValue', 
                             'AvgOrderValue', 'PurchaseVelocity', 'PaymentRate']
        
        available_features = [f for f in clustering_features if f in rfm_data.columns]
        print(f"📊 Using {len(available_features)} features for clustering: {available_features}")
        
        if len(available_features) < 3:
            print("⚠️ Insufficient features for clustering")
            return rfm_data, {}
        
        # Find optimal clusters
        cluster_metrics, optimal_k = self.optimal_clustering(rfm_data, available_features)
        
        # Apply optimal clustering
        X = rfm_data[available_features].fillna(0)
        X_scaled = self.scaler.fit_transform(X)
        
        # KMeans with optimal k
        kmeans = KMeans(n_clusters=optimal_k, random_state=self.config.RANDOM_STATE, n_init=10)
        rfm_data['Segment_KMeans'] = kmeans.fit_predict(X_scaled)
        
        # DBSCAN for outlier detection
        try:
            dbscan = DBSCAN(eps=0.5, min_samples=5)
            rfm_data['Segment_DBSCAN'] = dbscan.fit_predict(X_scaled)
            outliers_count = (rfm_data['Segment_DBSCAN'] == -1).sum()
            print(f"🔍 DBSCAN identified {outliers_count} outlier customers")
        except Exception as e:
            print(f"⚠️ DBSCAN failed: {e}")
            rfm_data['Segment_DBSCAN'] = 0
        
        # Business rule-based segmentation
        rfm_data['Segment_Business'] = self._business_rule_segmentation(rfm_data)
        
        # Segment profiling
        segment_profiles = self._profile_segments(rfm_data, 'Segment_KMeans')
        business_profiles = self._profile_segments(rfm_data, 'Segment_Business')
        
        # Store cluster models
        self.cluster_models['kmeans'] = kmeans
        self.cluster_models['scaler'] = self.scaler
        
        results = {
            'optimal_clusters': optimal_k,
            'cluster_metrics': cluster_metrics,
            'segment_profiles': segment_profiles,
            'business_segment_profiles': business_profiles,
            'features_used': available_features,
            'outliers_detected': (rfm_data['Segment_DBSCAN'] == -1).sum()
        }
        
        # Save segmentation results
        output_path = os.path.join(self.config.OUTPUT_DIR, "customer_segmentation_results.csv")
        rfm_data.to_csv(output_path, index=False)
        print(f"💾 Segmentation results saved: {output_path}")
        
        return rfm_data, results
    
    def _business_rule_segmentation(self, rfm_data: pd.DataFrame) -> pd.Series:
        """Business rule-based customer segmentation"""
        
        conditions = [
            # Champions: High value, recent, frequent
            (rfm_data['R_score'] >= 4) & (rfm_data['F_score'] >= 4) & (rfm_data['M_score'] >= 4),
            
            # Loyal Customers: Good across all metrics
            (rfm_data['R_score'] >= 3) & (rfm_data['F_score'] >= 3) & (rfm_data['M_score'] >= 3),
            
            # New Customers: Recent but low frequency
            (rfm_data['R_score'] >= 4) & (rfm_data['F_score'] <= 2),
            
            # Potential Loyalists: Recent with good monetary
            (rfm_data['R_score'] >= 3) & (rfm_data['F_score'] <= 3) & (rfm_data['M_score'] >= 3),
            
            # At Risk: Were valuable but declining
            (rfm_data['R_score'] <= 2) & (rfm_data['F_score'] >= 3) & (rfm_data['M_score'] >= 3),
            
            # Cannot Lose Them: High value but not recent
            (rfm_data['R_score'] <= 2) & (rfm_data['F_score'] >= 4) & (rfm_data['M_score'] >= 4),
            
            # Hibernating: Low recency, used to be good
            (rfm_data['R_score'] <= 2) & (rfm_data['F_score'] <= 2) & (rfm_data['M_score'] >= 3),
            
            # Lost Customers: Lowest across all
            (rfm_data['R_score'] <= 2) & (rfm_data['F_score'] <= 2) & (rfm_data['M_score'] <= 2)
        ]
        
        choices = [
            'Champions', 'Loyal_Customers', 'New_Customers', 'Potential_Loyalists',
            'At_Risk', 'Cannot_Lose_Them', 'Hibernating', 'Lost_Customers'
        ]
        
        return pd.Series(np.select(conditions, choices, default='Others'), 
                        index=rfm_data.index)
    
    def _profile_segments(self, data: pd.DataFrame, segment_col: str) -> Dict:
        """Create detailed segment profiles"""
        
        profiles = {}
        
        for segment in data[segment_col].unique():
            if pd.isna(segment):
                continue
                
            segment_data = data[data[segment_col] == segment]
            
            # Basic statistics
            basic_stats = {
                'size': len(segment_data),
                'percentage': len(segment_data) / len(data) * 100,
                'avg_recency': segment_data['Recency'].mean(),
                'avg_frequency': segment_data['Frequency'].mean(),
                'avg_monetary': segment_data['Monetary'].mean(),
                'total_value': segment_data['Monetary'].sum(),
                'avg_order_value': segment_data.get('AvgOrderValue', pd.Series([0])).mean(),
                'avg_payment_rate': segment_data.get('PaymentRate', pd.Series([0])).mean()
            }
            
            # Advanced characteristics
            characteristics = self._get_segment_characteristics(segment_data)
            
            # Business recommendations
            recommendations = self._get_segment_recommendations(segment, basic_stats, characteristics)
            
            profiles[str(segment)] = {
                **basic_stats,
                'characteristics': characteristics,
                'recommendations': recommendations
            }
        
        return profiles
    
    def _get_segment_characteristics(self, segment_data: pd.DataFrame) -> Dict:
        """Get detailed characteristics of a segment"""
        
        characteristics = {}
        
        # Value-based characteristics
        if 'Monetary' in segment_data.columns:
            characteristics['high_value_customers'] = (segment_data['Monetary'] > segment_data['Monetary'].quantile(0.8)).sum()
            characteristics['avg_transaction_value'] = segment_data['Monetary'].mean()
        
        # Frequency characteristics
        if 'Frequency' in segment_data.columns:
            characteristics['frequent_buyers'] = (segment_data['Frequency'] > segment_data['Frequency'].median()).sum()
            characteristics['avg_purchase_frequency'] = segment_data['Frequency'].mean()
        
        # Recency characteristics
        if 'Recency' in segment_data.columns:
            characteristics['recent_activity'] = (segment_data['Recency'] < 30).sum()
            characteristics['avg_days_since_last_purchase'] = segment_data['Recency'].mean()
        
        # Payment behavior
        if 'PaymentRate' in segment_data.columns:
            characteristics['reliable_payers'] = (segment_data['PaymentRate'] > 0.9).sum()
            characteristics['payment_reliability'] = segment_data['PaymentRate'].mean()
        
        # Customer lifecycle
        if 'CustomerLifetime' in segment_data.columns:
            characteristics['long_term_customers'] = (segment_data['CustomerLifetime'] > 365).sum()
            characteristics['avg_customer_lifetime'] = segment_data['CustomerLifetime'].mean()
        
        return characteristics
    
    def _get_segment_recommendations(self, segment_name: str, stats: Dict, characteristics: Dict) -> List[str]:
        """Generate business recommendations for each segment"""
        
        recommendations = []
        
        # Business rule-based recommendations
        if isinstance(segment_name, str):
            if 'Champions' in segment_name:
                recommendations.extend([
                    "🏆 VIP treatment: Offer exclusive deals and early access to new services",
                    "💎 Upselling opportunity: Introduce premium service tiers",
                    "📢 Referral program: Leverage as brand ambassadors"
                ])
            elif 'Loyal' in segment_name:
                recommendations.extend([
                    "🎁 Loyalty rewards: Implement point-based reward system",
                    "📈 Cross-selling: Introduce complementary services",
                    "🔄 Retention focus: Regular check-ins and satisfaction surveys"
                ])
            elif 'New' in segment_name:
                recommendations.extend([
                    "🤝 Onboarding: Provide excellent customer service experience",
                    "📚 Education: Share best practices and service capabilities",
                    "💰 Incentives: Offer new customer discounts for repeat business"
                ])
            elif 'At_Risk' in segment_name or 'Cannot_Lose' in segment_name:
                recommendations.extend([
                    "🚨 Immediate attention: Personal outreach to understand issues",
                    "💸 Win-back offers: Special pricing or service improvements",
                    "📞 Account management: Assign dedicated account manager"
                ])
            elif 'Lost' in segment_name or 'Hibernating' in segment_name:
                recommendations.extend([
                    "📧 Re-engagement campaign: Email marketing with special offers",
                    "🔄 Reactivation: Survey to understand why they stopped using services",
                    "💡 Innovation: Introduce new services that address their needs"
                ])
        
        # Data-driven recommendations based on characteristics
        payment_rate = characteristics.get('payment_reliability', 0)
        if payment_rate < 0.7:
            recommendations.append("⚠️ Payment terms: Consider shorter payment terms or credit checks")
        
        frequency = characteristics.get('avg_purchase_frequency', 0)
        if frequency < 2:
            recommendations.append("📈 Frequency boost: Implement regular service contracts or subscriptions")
        
        return recommendations
    
    def predict_customer_segment(self, new_customer_data: pd.DataFrame) -> pd.DataFrame:
        """Predict segments for new customers"""
        
        if 'kmeans' not in self.cluster_models:
            raise ValueError("Segmentation models not trained yet")
        
        # Prepare features
        enhanced_rfm = self.compute_enhanced_rfm(new_customer_data)
        if enhanced_rfm is None:
            return pd.DataFrame()
        
        clustering_features = ['Recency', 'Frequency', 'Monetary', 'CustomerValue', 
                             'AvgOrderValue', 'PurchaseVelocity', 'PaymentRate']
        available_features = [f for f in clustering_features if f in enhanced_rfm.columns]
        
        X = enhanced_rfm[available_features].fillna(0)
        X_scaled = self.cluster_models['scaler'].transform(X)
        
        # Predict segments
        predicted_segments = self.cluster_models['kmeans'].predict(X_scaled)
        enhanced_rfm['Predicted_Segment'] = predicted_segments
        
        # Add business segment classification
        enhanced_rfm['Predicted_Business_Segment'] = self._business_rule_segmentation(enhanced_rfm)
        
        return enhanced_rfm
    
    def analyze_segment_migration(self, historical_segments: pd.DataFrame,
                                current_segments: pd.DataFrame) -> Dict[str, Any]:
        """Analyze how customers move between segments over time"""
        
        if 'CustomerKey' not in historical_segments.columns or 'CustomerKey' not in current_segments.columns:
            return {}
        
        # Merge historical and current segments
        migration_data = historical_segments[['CustomerKey', 'Segment_Business']].merge(
            current_segments[['CustomerKey', 'Segment_Business']], 
            on='CustomerKey', 
            suffixes=('_historical', '_current')
        )
        
        # Calculate migration matrix
        migration_matrix = pd.crosstab(
            migration_data['Segment_Business_historical'],
            migration_data['Segment_Business_current'],
            normalize='index'
        ) * 100
        
        # Identify significant migrations
        migrations = []
        for hist_seg in migration_matrix.index:
            for curr_seg in migration_matrix.columns:
                if hist_seg != curr_seg and migration_matrix.loc[hist_seg, curr_seg] > 10:  # >10% migration
                    migrations.append({
                        'from_segment': hist_seg,
                        'to_segment': curr_seg,
                        'migration_rate': migration_matrix.loc[hist_seg, curr_seg],
                        'customer_count': len(migration_data[
                            (migration_data['Segment_Business_historical'] == hist_seg) &
                            (migration_data['Segment_Business_current'] == curr_seg)
                        ])
                    })
        
        return {
            'migration_matrix': migration_matrix,
            'significant_migrations': migrations,
            'stable_customers': len(migration_data[
                migration_data['Segment_Business_historical'] == migration_data['Segment_Business_current']
            ]),
            'total_customers_tracked': len(migration_data)
        }