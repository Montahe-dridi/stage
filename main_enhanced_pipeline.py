# ML/enhanced_main_pipeline.py

import pandas as pd
import numpy as np
import json
from datetime import datetime
from typing import Dict, Any, Optional, List
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ML.config.model_config import ModelConfig
from ML.data.loaders import DataLoader
from ML.pipelines.training_pipeline import MLTrainingPipeline
from ML.visualization.interactive_dash import InteractiveDashboard
from ML.evaluation.monitoring import ModelMonitoringPipeline

class EnhancedMLPipeline:
    """Enhanced ML pipeline with comprehensive analytics"""
    
    def __init__(self, sample_limit: Optional[int] = None):
        self.config = ModelConfig()
        self.sample_limit = sample_limit
        self.results = {}
        self.data_loader = DataLoader()
        self.dashboard = InteractiveDashboard(self.config)
        
    def run_complete_pipeline(self) -> Dict[str, Any]:
        """Run the complete enhanced ML pipeline"""
        
        print("🚀 Starting Enhanced ML Pipeline for TRALIS Analytics")
        print("=" * 60)
        
        # 1. Data Loading
        print("\n📥 STEP 1: Enhanced Data Loading")
        shipments = self.data_loader.load_shipments(self.sample_limit)
        invoices = self.data_loader.load_invoices(self.sample_limit)
        
        if shipments.empty or invoices.empty:
            raise ValueError("❌ No data loaded - check database connection")
        
        data_summary = self.data_loader.get_data_summary()
        print(f"✅ Data loaded successfully")
        for key, summary in data_summary.items():
            print(f"  🔹 {key}: {summary['rows']:,} rows, {summary['columns']} columns")
        
        # 2. Advanced Preprocessing & Feature Engineering
        print("\n🔧 STEP 2: Advanced Feature Engineering")
        from ML.data.preprocessors import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        shipments_enhanced = preprocessor.preprocess_shipments(shipments)
        invoices_enhanced = preprocessor.preprocess_invoices(invoices)
        
        print(f"🔹 Shipment features: {len(shipments_enhanced.columns)} (added {len(shipments_enhanced.columns) - len(shipments.columns)} new)")
        print(f"🔹 Invoice features: {len(invoices_enhanced.columns)} (added {len(invoices_enhanced.columns) - len(invoices.columns)} new)")
        
        # 3. Regression Models
        print("\n🤖 STEP 3: Advanced Regression Models")
        training_pipeline = MLTrainingPipeline(self.config)
        
        # Delivery variance prediction
        if 'DeliveryVariance' in shipments_enhanced.columns:
            print("📦 Training delivery variance prediction models...")
            delivery_results = training_pipeline.run_regression_pipeline(
                shipments_enhanced, 'DeliveryVariance',
                algorithms=['random_forest', 'gradient_boost', 'ridge'],
                enable_tuning=True
            )
            if delivery_results:
                self.results['delivery_variance_models'] = delivery_results
        
        # Invoice profit prediction
        if 'InvoiceProfit' in invoices_enhanced.columns or 'NetAmount' in invoices_enhanced.columns:
            print("💰 Training invoice profit prediction models...")
            # Create profit target if not exists
            if 'InvoiceProfit' not in invoices_enhanced.columns:
                invoices_enhanced['InvoiceProfit'] = invoices_enhanced['NetAmount'] * 0.3  # 30% margin estimate
            
            profit_results = training_pipeline.run_regression_pipeline(
                invoices_enhanced, 'InvoiceProfit',
                algorithms=['random_forest', 'gradient_boost', 'lasso'],
                enable_tuning=True
            )
            if profit_results:
                self.results['invoice_profit_models'] = profit_results
        
        # 4. Classification Models
        print("\n🧠 STEP 4: Advanced Classification Models")
        
        # On-time delivery prediction
        if 'OnTimeDeliveryFlag' in shipments_enhanced.columns:
            print("🎯 Training on-time delivery prediction models...")
            ontime_results = training_pipeline.run_classification_pipeline(
                shipments_enhanced, 'OnTimeDeliveryFlag',
                algorithms=['random_forest', 'gradient_boost', 'logistic'],
                enable_tuning=True
            )
            if ontime_results:
                self.results['ontime_delivery_models'] = ontime_results
        
        # Payment status prediction
        if 'PaymentStatus' in invoices_enhanced.columns:
            print("💳 Training payment status prediction models...")
            payment_results = training_pipeline.run_classification_pipeline(
                invoices_enhanced, 'PaymentStatus',
                algorithms=['random_forest', 'logistic'],
                enable_tuning=True
            )
            if payment_results:
                self.results['payment_status_models'] = payment_results
        
        # 5. Advanced Time Series Forecasting
        print("\n📈 STEP 5: Advanced Time Series Forecasting")
        
        # Daily shipment forecasting
        if 'ShipmentDate' in shipments_enhanced.columns:
            print("📅 Generating shipment volume forecasts...")
            shipment_ts_results = training_pipeline.run_time_series_pipeline(
                shipments_enhanced, 'ShipmentDate', 'ShipmentValue', 
                horizon=self.config.TS_HORIZON_DAYS
            )
            if shipment_ts_results:
                self.results['shipment_forecasting'] = shipment_ts_results
        
        # Monthly invoice forecasting
        if 'InvoiceDate' in invoices_enhanced.columns:
            print("💰 Generating invoice revenue forecasts...")
            invoice_ts_results = training_pipeline.run_time_series_pipeline(
                invoices_enhanced, 'InvoiceDate', 'NetAmount', horizon=30
            )
            if invoice_ts_results:
                self.results['invoice_forecasting'] = invoice_ts_results
        
        # 6. Advanced Customer Segmentation
        print("\n👥 STEP 6: Advanced Customer Segmentation")
        segmentation_results = self._run_customer_segmentation(invoices_enhanced)
        if segmentation_results:
            self.results['customer_segmentation'] = segmentation_results
        
        # 7. Profitability Analysis
        print("\n💰 STEP 7: Enhanced Profitability Analysis")
        profitability_results = self._advanced_profitability_analysis(
            invoices_enhanced, shipments_enhanced, 
            segmentation_results.get('segmented_data') if segmentation_results else None
        )
        self.results['profitability_analysis'] = profitability_results
        
        # 8. Interactive Dashboards
        print("\n📊 STEP 8: Interactive Dashboard Generation")
        dashboard_paths = self._generate_interactive_dashboards(
            shipments_enhanced, invoices_enhanced, 
            segmentation_results.get('segmented_data') if segmentation_results else None
        )
        self.results['dashboards'] = dashboard_paths
        
        # 9. Model Monitoring Setup
        print("\n🔍 STEP 9: Model Monitoring Setup")
        monitoring_results = self._setup_model_monitoring(shipments_enhanced, invoices_enhanced)
        self.results['monitoring'] = monitoring_results
        
        # 10. Generate Comprehensive Report
        print("\n📋 STEP 10: Generating Comprehensive Report")
        final_report = self._generate_final_report()
        
        print("\n🎉 Enhanced ML Pipeline Completed Successfully!")
        print("=" * 60)
        print(f"📊 Total models trained: {self._count_trained_models()}")
        print(f"📈 Dashboards created: {len(dashboard_paths)}")
        print(f"💾 Results saved to: {self.config.OUTPUT_DIR}")
        
        return final_report
    
    def _run_customer_segmentation(self, invoices: pd.DataFrame) -> Dict[str, Any]:
        """Run advanced customer segmentation"""
        
        try:
            from ML.models.clustering.customer_segmentation import AdvancedCustomerSegmentation
            
            segmentation = AdvancedCustomerSegmentation(self.config)
            
            # Compute enhanced RFM
            enhanced_rfm = segmentation.compute_enhanced_rfm(invoices)
            
            if enhanced_rfm is None or len(enhanced_rfm) < 10:
                print("⚠️ Insufficient data for customer segmentation")
                return None
            
            # Advanced segmentation
            segmented_customers, segmentation_analysis = segmentation.advanced_segmentation(enhanced_rfm)
            
            print(f"✅ Segmented {len(segmented_customers)} customers into {segmentation_analysis['optimal_clusters']} groups")
            
            # Save results
            segmented_customers.to_csv(os.path.join(self.config.OUTPUT_DIR, "customer_segments.csv"), index=False)
            
            return {
                'rfm_data': enhanced_rfm,
                'segmented_data': segmented_customers,
                'analysis_results': segmentation_analysis
            }
            
        except Exception as e:
            print(f"❌ Customer segmentation failed: {e}")
            return None
    
    def _advanced_profitability_analysis(self, invoices: pd.DataFrame, 
                                       shipments: pd.DataFrame,
                                       segmented_customers: pd.DataFrame = None) -> Dict:
        """Enhanced profitability analysis with segmentation insights"""
        
        print("💰 Analyzing customer profitability...")
        
        # Customer profitability metrics
        customer_profit = invoices.groupby('CustomerKey').agg({
            'NetAmount': ['sum', 'mean', 'count'],
            'TaxAmount': 'sum',
            'InvoiceProfit': 'sum' if 'InvoiceProfit' in invoices.columns else 'mean'
        }).round(2)
        
        customer_profit.columns = ['TotalRevenue', 'AvgOrderValue', 'OrderCount', 
                                 'TotalTax', 'TotalProfit']
        customer_profit['ProfitMargin'] = (customer_profit['TotalProfit'] / 
                                         customer_profit['TotalRevenue']).fillna(0)
        
        # Customer lifetime value estimation
        customer_ltv = self._estimate_customer_ltv(invoices)
        
        # Merge with segments if available
        if segmented_customers is not None and 'CustomerKey' in segmented_customers.columns:
            profit_with_segments = customer_profit.merge(
                segmented_customers[['CustomerKey', 'Segment_KMeans', 'Segment_Business']],
                on='CustomerKey', how='left'
            )
            
            # Segment profitability analysis
            segment_profit = profit_with_segments.groupby('Segment_Business').agg({
                'TotalRevenue': ['sum', 'mean', 'count'],
                'TotalProfit': ['sum', 'mean'],
                'ProfitMargin': 'mean'
            }).round(2)
            
            print(f"📊 Analyzed profitability across {len(segment_profit)} customer segments")
        else:
            profit_with_segments = customer_profit
            segment_profit = pd.DataFrame()
        
        # Save results
        customer_profit.to_csv(os.path.join(self.config.OUTPUT_DIR, "customer_profitability.csv"), index=False)
        if not segment_profit.empty:
            segment_profit.to_csv(os.path.join(self.config.OUTPUT_DIR, "segment_profitability.csv"), index=False)
        
        return {
            'customer_profitability': customer_profit,
            'segment_profitability': segment_profit,
            'customer_ltv': customer_ltv,
            'top_customers': customer_profit.nlargest(20, 'TotalRevenue'),
            'most_profitable_segments': segment_profit.nlargest(5, ('TotalProfit', 'sum')) if not segment_profit.empty else pd.DataFrame()
        }
    
    def _estimate_customer_ltv(self, invoices: pd.DataFrame) -> pd.DataFrame:
        """Estimate Customer Lifetime Value"""
        
        # Customer metrics for LTV calculation
        customer_metrics = invoices.groupby('CustomerKey').agg({
            'NetAmount': ['sum', 'mean'],
            'InvoiceDate': ['min', 'max', 'count']
        })
        
        customer_metrics.columns = ['TotalSpent', 'AvgOrderValue', 'FirstOrder', 'LastOrder', 'OrderCount']
        
        # Calculate customer age and purchase frequency
        customer_metrics['CustomerAge'] = (customer_metrics['LastOrder'] - 
                                         customer_metrics['FirstOrder']).dt.days
        customer_metrics['PurchaseFrequency'] = (customer_metrics['OrderCount'] / 
                                               (customer_metrics['CustomerAge'] + 1))
        
        # Simple LTV calculation: AOV * Purchase Frequency * Predicted Lifespan
        customer_metrics['PredictedLifespan'] = customer_metrics['CustomerAge'] * 1.5  # Assume 50% growth
        customer_metrics['EstimatedLTV'] = (customer_metrics['AvgOrderValue'] * 
                                          customer_metrics['PurchaseFrequency'] * 
                                          customer_metrics['PredictedLifespan'])
        
        return customer_metrics.reset_index()
    
    def _generate_interactive_dashboards(self, shipments: pd.DataFrame, 
                                       invoices: pd.DataFrame,
                                       segmented_customers: pd.DataFrame = None) -> List[str]:
        """Generate all interactive dashboards"""
        
        dashboard_paths = []
        
        try:
            # Shipment performance dashboard
            print("  📦 Creating shipment performance dashboard...")
            shipment_fig = self.dashboard.create_shipment_performance_dashboard(shipments)
            path1 = self.dashboard.save_dashboard_html(shipment_fig, "shipment_performance_dashboard")
            dashboard_paths.append(path1)
        except Exception as e:
            print(f"  ❌ Shipment dashboard failed: {e}")
        
        try:
            # Customer segmentation dashboard
            if segmented_customers is not None:
                print("  👥 Creating customer segmentation dashboard...")
                rfm_fig = self.dashboard.create_customer_segmentation_dashboard(segmented_customers)
                path2 = self.dashboard.save_dashboard_html(rfm_fig, "customer_segmentation_dashboard")
                dashboard_paths.append(path2)
        except Exception as e:
            print(f"  ❌ Segmentation dashboard failed: {e}")
        
        try:
            # Model performance comparison
            print("  🎯 Creating model performance dashboard...")
            evaluation_results = self._extract_evaluation_results()
            if evaluation_results:
                model_fig = self.dashboard.create_model_performance_comparison(evaluation_results)
                path3 = self.dashboard.save_dashboard_html(model_fig, "model_performance_dashboard")
                dashboard_paths.append(path3)
        except Exception as e:
            print(f"  ❌ Model performance dashboard failed: {e}")
        
        try:
            # Business KPI dashboard
            print("  📊 Creating business KPI dashboard...")
            kpi_fig = self.dashboard.create_business_kpi_dashboard(shipments, invoices, segmented_customers)
            path4 = self.dashboard.save_dashboard_html(kpi_fig, "business_kpi_dashboard")
            dashboard_paths.append(path4)
        except Exception as e:
            print(f"  ❌ Business KPI dashboard failed: {e}")
        
        print(f"✅ Generated {len(dashboard_paths)} interactive dashboards")
        return dashboard_paths
    
    def _extract_evaluation_results(self) -> List[Dict]:
        """Extract evaluation results from trained models"""
        evaluation_results = []
        
        for pipeline_name, pipeline_results in self.results.items():
            if isinstance(pipeline_results, dict) and 'all_results' in pipeline_results:
                for model_name, model_result in pipeline_results['all_results'].items():
                    if 'evaluation' in model_result:
                        eval_data = model_result['evaluation'].copy()
                        eval_data['pipeline'] = pipeline_name
                        evaluation_results.append(eval_data)
        
        return evaluation_results
    
    def _setup_model_monitoring(self, shipments: pd.DataFrame, 
                              invoices: pd.DataFrame) -> Dict:
        """Setup model monitoring and drift detection"""
        
        monitoring = ModelMonitoringPipeline(self.config)
        
        # Set baseline statistics for monitoring
        baseline_stats = {
            'shipment_data': {
                'mean_weight': shipments['TotalWeight'].mean(),
                'mean_value': shipments['ShipmentValue'].mean(),
                'ontime_rate': shipments.get('OnTimeDeliveryFlag', pd.Series([0.8])).mean(),
                'avg_packages': shipments['TotalPackages'].mean()
            },
            'invoice_data': {
                'mean_amount': invoices['NetAmount'].mean(),
                'payment_rate': invoices.get('PaymentStatus', pd.Series([1])).mean(),
                'avg_tax_rate': invoices.get('TaxRate', pd.Series([0.2])).mean()
            }
        }
        
        monitoring.baseline_stats = baseline_stats
        
        # Save monitoring configuration
        monitoring_config = {
            'baseline_timestamp': datetime.now().isoformat(),
            'baseline_stats': baseline_stats,
            'monitoring_thresholds': {
                'drift_threshold': 0.05,
                'performance_degradation_threshold': 0.1,
                'data_quality_threshold': 0.95
            },
            'monitoring_schedule': {
                'drift_check_frequency': 'weekly',
                'performance_check_frequency': 'daily',
                'retraining_frequency': 'monthly'
            }
        }
        
        config_path = os.path.join(self.config.OUTPUT_DIR, "monitoring_config.json")
        with open(config_path, 'w') as f:
            json.dump(monitoring_config, f, indent=2, default=str)
        
        print(f"✅ Monitoring configuration saved: {config_path}")
        return monitoring_config
    
    def _count_trained_models(self) -> int:
        """Count total number of trained models"""
        count = 0
        for key, value in self.results.items():
            if isinstance(value, dict) and 'all_results' in value:
                count += len(value['all_results'])
        return count
    
    def _generate_final_report(self) -> Dict[str, Any]:
        """Generate comprehensive final report"""
        
        report = {
            'pipeline_info': {
                'execution_timestamp': datetime.now().isoformat(),
                'pipeline_version': '2.0_enhanced',
                'data_sample_limit': self.sample_limit,
                'total_models_trained': self._count_trained_models()
            },
            'data_summary': self.data_loader.get_data_summary(),
            'model_results': {},
            'business_insights': {},
            'recommendations': []
        }
        
        # Extract key model performance metrics
        for pipeline_name, pipeline_results in self.results.items():
            if isinstance(pipeline_results, dict) and 'best_model' in pipeline_results:
                best_model = pipeline_results['best_model']
                best_results = pipeline_results['all_results'][best_model]['evaluation']
                
                report['model_results'][pipeline_name] = {
                    'best_algorithm': best_model,
                    'performance_metrics': best_results,
                    'feature_count': len(pipeline_results.get('selected_features', []))
                }
        
        # Business insights
        if 'customer_segmentation' in self.results:
            seg_results = self.results['customer_segmentation']['analysis_results']
            report['business_insights']['customer_segments'] = {
                'total_segments': seg_results['optimal_clusters'],
                'segment_profiles': seg_results['segment_profiles']
            }
        
        if 'profitability_analysis' in self.results:
            profit_results = self.results['profitability_analysis']
            if not profit_results['customer_profitability'].empty:
                top_customer = profit_results['customer_profitability']['TotalRevenue'].idxmax()
                avg_margin = profit_results['customer_profitability']['ProfitMargin'].mean()
                
                report['business_insights']['profitability'] = {
                    'top_revenue_customer': int(top_customer),
                    'avg_profit_margin': float(avg_margin),
                    'total_customers_analyzed': len(profit_results['customer_profitability'])
                }
        
        # Generate recommendations
        report['recommendations'] = self._generate_recommendations()
        
        # Save comprehensive report
        report_path = os.path.join(self.config.REPORTS_DIR, "comprehensive_ml_report.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Generate executive summary
        self._generate_executive_summary(report)
        
        print(f"📊 Comprehensive report saved: {report_path}")
        return report
    
    def _generate_recommendations(self) -> List[str]:
        """Generate business recommendations based on analysis results"""
        
        recommendations = []
        
        # Model performance recommendations
        for pipeline_name, pipeline_results in self.results.items():
            if isinstance(pipeline_results, dict) and 'best_model' in pipeline_results:
                best_model = pipeline_results['best_model']
                best_score = pipeline_results['all_results'][best_model]['evaluation']
                
                if 'regression' in pipeline_name:
                    r2_score = best_score.get('r2_score', 0)
                    if r2_score < self.config.MIN_R2:
                        recommendations.append(
                            f"⚠️ {pipeline_name}: R² score ({r2_score:.3f}) below threshold. "
                            "Consider more data or advanced feature engineering."
                        )
                    else:
                        recommendations.append(
                            f"✅ {pipeline_name}: Good performance (R² = {r2_score:.3f}). "
                            f"Best algorithm: {best_model}"
                        )
                
                elif 'classification' in pipeline_name:
                    accuracy = best_score.get('accuracy', 0)
                    if accuracy < self.config.MIN_ACCURACY:
                        recommendations.append(
                            f"⚠️ {pipeline_name}: Accuracy ({accuracy:.3f}) below threshold. "
                            "Consider class balancing or ensemble methods."
                        )
                    else:
                        recommendations.append(
                            f"✅ {pipeline_name}: Good performance (Accuracy = {accuracy:.3f}). "
                            f"Best algorithm: {best_model}"
                        )
        
        # Business recommendations
        if 'customer_segmentation' in self.results:
            seg_results = self.results['customer_segmentation']['analysis_results']
            recommendations.append(
                f"👥 Customer base segmented into {seg_results['optimal_clusters']} groups. "
                "Implement targeted marketing strategies for each segment."
            )
        
        # Time series recommendations
        if any('forecasting' in key for key in self.results.keys()):
            recommendations.append(
                "📈 Time series forecasting models ready for demand planning. "
                "Integrate with inventory management and resource allocation systems."
            )
        
        return recommendations
    
    def _generate_executive_summary(self, report: Dict[str, Any]):
        """Generate executive summary in markdown format"""
        
        summary_md = f"""# 📊 TRALIS ML Analytics - Executive Summary

## 📈 Pipeline Execution Summary
- **Execution Date**: {report['pipeline_info']['execution_timestamp'][:10]}
- **Pipeline Version**: {report['pipeline_info']['pipeline_version']}
- **Models Trained**: {report['pipeline_info']['total_models_trained']}
- **Data Records Processed**: {sum(summary.get('rows', 0) for summary in report['data_summary'].values())}

## 🎯 Key Performance Metrics

### Model Performance
"""
        
        for model_name, model_info in report['model_results'].items():
            algorithm = model_info['best_algorithm']
            metrics = model_info['performance_metrics']
            
            if 'r2_score' in metrics:
                summary_md += f"- **{model_name}**: {algorithm} (R² = {metrics['r2_score']:.3f}, RMSE = {metrics['rmse']:.2f})\n"
            elif 'accuracy' in metrics:
                summary_md += f"- **{model_name}**: {algorithm} (Accuracy = {metrics['accuracy']:.3f}, F1 = {metrics.get('f1_score', 0):.3f})\n"
        
        summary_md += "\n### Business Insights\n"
        
        insights = report['business_insights']
        if 'customer_segments' in insights:
            seg_count = insights['customer_segments']['total_segments']
            summary_md += f"- **Customer Segmentation**: {seg_count} distinct customer segments identified\n"
        
        if 'profitability' in insights:
            avg_margin = insights['profitability']['avg_profit_margin']
            total_customers = insights['profitability']['total_customers_analyzed']
            summary_md += f"- **Profitability Analysis**: {total_customers} customers analyzed, average margin: {avg_margin:.1%}\n"
        
        summary_md += "\n## 🚀 Key Recommendations\n\n"
        for i, rec in enumerate(report['recommendations'], 1):
            summary_md += f"{i}. {rec}\n"
        
        summary_md += f"""
## 📁 Output Files Generated
- **Interactive Dashboards**: `{self.config.OUTPUT_DIR}/*.html`
- **Model Files**: `{self.config.MODEL_DIR}/*.joblib`
- **Diagnostic Plots**: `{self.config.PLOTS_DIR}/*.png`
- **Data Outputs**: `{self.config.OUTPUT_DIR}/*.csv`
- **Reports**: `{self.config.REPORTS_DIR}/*.json`

## 🔄 Next Steps
1. Review model performance metrics and validate business relevance
2. Deploy best-performing models to production environment
3. Set up automated monitoring and retraining schedules
4. Integrate insights into business decision-making processes
5. Configure alerts for model performance degradation

## 📞 Support & Maintenance
- Monitor model performance through generated dashboards
- Check monitoring alerts regularly
- Retrain models monthly or when performance degrades
- Update feature engineering based on new business requirements
"""
        
        # Save executive summary
        summary_path = os.path.join(self.config.REPORTS_DIR, "executive_summary.md")
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(summary_md)
        
        print(f"📋 Executive summary saved: {summary_path}")

    def run_selective_pipeline(self, components: List[str]) -> Dict[str, Any]:
        """Run only selected components of the pipeline"""
        
        print(f"🎯 Running selective pipeline: {components}")
        
        # Load data first
        shipments = self.data_loader.load_shipments(self.sample_limit)
        invoices = self.data_loader.load_invoices(self.sample_limit)
        
        # Preprocess data
        from ML.data.preprocessors import DataPreprocessor
        preprocessor = DataPreprocessor()
        shipments_enhanced = preprocessor.preprocess_shipments(shipments)
        invoices_enhanced = preprocessor.preprocess_invoices(invoices)
        
        training_pipeline = MLTrainingPipeline(self.config)
        
        # Run selected components
        if 'regression' in components:
            print("\n🤖 Running regression models...")
            if 'DeliveryVariance' in shipments_enhanced.columns:
                delivery_results = training_pipeline.run_regression_pipeline(
                    shipments_enhanced, 'DeliveryVariance'
                )
                if delivery_results:
                    self.results['delivery_variance_models'] = delivery_results
        
        if 'classification' in components:
            print("\n🧠 Running classification models...")
            if 'OnTimeDeliveryFlag' in shipments_enhanced.columns:
                ontime_results = training_pipeline.run_classification_pipeline(
                    shipments_enhanced, 'OnTimeDeliveryFlag'
                )
                if ontime_results:
                    self.results['ontime_delivery_models'] = ontime_results
        
        if 'timeseries' in components:
            print("\n📈 Running time series models...")
            if 'ShipmentDate' in shipments_enhanced.columns:
                ts_results = training_pipeline.run_time_series_pipeline(
                    shipments_enhanced, 'ShipmentDate', 'ShipmentValue'
                )
                if ts_results:
                    self.results['shipment_forecasting'] = ts_results
        
        if 'segmentation' in components:
            print("\n👥 Running customer segmentation...")
            segmentation_results = self._run_customer_segmentation(invoices_enhanced)
            if segmentation_results:
                self.results['customer_segmentation'] = segmentation_results
        
        # Generate final report
        final_report = self._generate_final_report()
        
        print(f"\n✅ Selective pipeline completed for: {components}")
        return final_report