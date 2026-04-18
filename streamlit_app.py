"""
Omics Analyzer - Streamlit Web Application
A user-friendly tool for analyzing gene expression from public datasets.
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import requests
import os
import pickle
import re
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Any, Optional
import warnings

# Page config
st.set_page_config(
    page_title="Omics Analyzer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .result-up {
        background-color: #fee2e2;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #ef4444;
    }
    .result-down {
        background-color: #dbeafe;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #3b82f6;
    }
    .result-ns {
        background-color: #f3f4f6;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #9ca3af;
    }
    .dataset-card {
        background-color: #f8fafc;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ============ Data Classes ============

class QueryParser:
    """Parses natural language queries."""
    
    DISEASE_PATTERNS = {
        'ipf': ['ipf', 'idiopathic pulmonary fibrosis', 'pulmonary fibrosis', 'lung fibrosis'],
        'copd': ['copd', 'chronic obstructive pulmonary disease', 'emphysema'],
        'asthma': ['asthma', 'allergic asthma', 'severe asthma'],
        'lung_cancer': ['lung cancer', 'nsclc', 'sclc', 'lung adenocarcinoma'],
        'covid19': ['covid', 'covid-19', 'sars-cov-2', 'coronavirus'],
    }
    
    TISSUE_PATTERNS = {
        'lung': ['lung', 'pulmonary', 'bronchial', 'alveolar', 'airway'],
        'blood': ['blood', 'pbmc', 'peripheral blood'],
    }
    
    GENE_SYNONYMS = {
        'LPA1': 'LPAR1', 'EDG2': 'LPAR1', 'LPA2': 'LPAR2',
        'IL11R': 'IL11RA', 'TGF-B1': 'TGFB1', 'TGFB': 'TGFB1',
        'SMA': 'ACTA2', 'ALPHA-SMA': 'ACTA2', 'VEGF': 'VEGFA',
    }
    
    COMMON_GENES = [
        'LPAR1', 'LPA1', 'IL11RA', 'TGFB1', 'COL1A1', 'COL1A2', 'COL3A1',
        'ACTA2', 'MMP1', 'MMP2', 'MMP7', 'MMP9', 'TIMP1', 'FN1', 'SPP1',
        'CTGF', 'PDGFA', 'PDGFB', 'VEGFA', 'IL6', 'IL1B', 'TNF', 'CCL2',
        'CCL18', 'MUC5B', 'SFTPC', 'KRT5', 'KRT17', 'WNT5A', 'NOTCH1',
    ]
    
    def parse(self, query: str) -> Dict[str, Any]:
        query_lower = query.lower()
        
        # Find disease
        disease = None
        for key, patterns in self.DISEASE_PATTERNS.items():
            if any(p in query_lower for p in patterns):
                disease = key
                break
        
        # Find tissue
        tissue = None
        for key, patterns in self.TISSUE_PATTERNS.items():
            if any(p in query_lower for p in patterns):
                tissue = key
                break
        
        # Extract genes
        genes = self._extract_genes(query)
        
        return {
            'disease': disease or 'ipf',
            'tissue': tissue or 'lung',
            'genes': genes
        }
    
    def _extract_genes(self, query: str) -> List[str]:
        genes = []
        query_upper = query.upper()
        
        for gene in self.COMMON_GENES:
            if re.search(r'\b' + re.escape(gene) + r'\b', query_upper):
                canonical = self.GENE_SYNONYMS.get(gene, gene)
                if canonical not in genes:
                    genes.append(canonical)
        
        return genes
    
    def normalize_gene(self, gene: str) -> str:
        return self.GENE_SYNONYMS.get(gene.upper(), gene.upper())


class GEOFetcher:
    """Fetches data from NCBI GEO."""
    
    def __init__(self):
        self.cache_dir = "cache"
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def get_curated_ipf_datasets(self) -> List[Dict]:
        return [
            {
                'id': 'GSE47460',
                'title': 'LGRC - IPF lung tissue (large cohort)',
                'summary': 'Gene expression from IPF patients and controls from the Lung Genomics Research Consortium.',
                'samples': 582,
            },
            {
                'id': 'GSE32537',
                'title': 'IPF versus Control Lung',
                'summary': 'Comparison of gene expression between IPF and control lung tissue.',
                'samples': 167,
            },
            {
                'id': 'GSE53845',
                'title': 'IPF Lung Transcriptomics',
                'summary': 'Transcriptomic analysis of IPF vs normal lung.',
                'samples': 48,
            },
            {
                'id': 'GSE24206',
                'title': 'IPF Lung Tissue Study',
                'summary': 'Gene expression in IPF lung tissue compared to healthy controls.',
                'samples': 23,
            },
        ]
    
    def fetch_dataset(self, dataset_id: str) -> Optional[Dict]:
        """Fetch dataset - tries cache first, then downloads."""
        cache_path = os.path.join(self.cache_dir, f"{dataset_id}.pkl")
        
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except:
                pass
        
        # Try to download using GEOparse
        try:
            import GEOparse
            with st.spinner(f"Downloading {dataset_id} from GEO (this may take a minute)..."):
                gse = GEOparse.get_GEO(geo=dataset_id, destdir=self.cache_dir, silent=True)
                
                expression_data = None
                sample_info = {}
                gene_info = {}
                
                for gsm_name, gsm in gse.gsms.items():
                    sample_info[gsm_name] = {
                        'title': gsm.metadata.get('title', [''])[0],
                        'characteristics': gsm.metadata.get('characteristics_ch1', []),
                        'source': gsm.metadata.get('source_name_ch1', [''])[0],
                    }
                    
                    if hasattr(gsm, 'table') and gsm.table is not None and not gsm.table.empty:
                        if expression_data is None:
                            expression_data = pd.DataFrame(index=gsm.table['ID_REF'])
                        if 'VALUE' in gsm.table.columns:
                            expression_data[gsm_name] = gsm.table['VALUE'].values
                
                for gpl_name, gpl in gse.gpls.items():
                    if hasattr(gpl, 'table') and gpl.table is not None:
                        for col in ['Gene Symbol', 'GENE_SYMBOL', 'gene_symbol', 'Symbol']:
                            if col in gpl.table.columns:
                                id_col = 'ID' if 'ID' in gpl.table.columns else gpl.table.columns[0]
                                gene_info = dict(zip(gpl.table[id_col], gpl.table[col]))
                                break
                
                groups = self._classify_samples(sample_info)
                
                result = {
                    'id': dataset_id,
                    'expression': expression_data,
                    'samples': sample_info,
                    'genes': gene_info,
                    'groups': groups,
                }
                
                with open(cache_path, 'wb') as f:
                    pickle.dump(result, f)
                
                return result
        except Exception as e:
            st.error(f"Could not download {dataset_id}: {str(e)}")
            return None
    
    def _classify_samples(self, sample_info: Dict) -> Dict[str, List[str]]:
        groups = {'disease': [], 'control': [], 'unknown': []}
        
        disease_patterns = ['ipf', 'fibrosis', 'disease', 'patient', 'affected']
        control_patterns = ['control', 'normal', 'healthy', 'donor']
        
        for sample_id, info in sample_info.items():
            text = ' '.join([
                info.get('title', ''),
                info.get('source', ''),
                ' '.join(info.get('characteristics', []))
            ]).lower()
            
            is_disease = any(p in text for p in disease_patterns)
            is_control = any(p in text for p in control_patterns)
            
            if is_control and not is_disease:
                groups['control'].append(sample_id)
            elif is_disease:
                groups['disease'].append(sample_id)
            else:
                groups['unknown'].append(sample_id)
        
        return groups


class ExpressionAnalyzer:
    """Analyzes differential expression."""
    
    def __init__(self):
        self.log2_threshold = 1.0
        self.pvalue_threshold = 0.05
    
    def _find_gene_probes(self, expression_df, gene_mapping, gene_symbol):
        gene_upper = gene_symbol.upper()
        matching_probes = []
        
        for probe_id, symbol in gene_mapping.items():
            if not symbol or not isinstance(symbol, str):
                continue
            symbols = [s.strip().upper() for s in str(symbol).replace('///', ' ').replace('//', ' ').split()]
            if gene_upper in symbols:
                if probe_id in expression_df.index:
                    matching_probes.append(probe_id)
        
        return matching_probes
    
    def _get_gene_expression(self, expression_df, gene_mapping, gene_symbol, samples):
        probes = self._find_gene_probes(expression_df, gene_mapping, gene_symbol)
        
        if not probes:
            return None
        
        valid_samples = [s for s in samples if s in expression_df.columns]
        if not valid_samples:
            return None
        
        if len(probes) == 1:
            values = expression_df.loc[probes[0], valid_samples]
        else:
            values = expression_df.loc[probes, valid_samples].mean(axis=0)
        
        return pd.to_numeric(values, errors='coerce')
    
    def analyze_gene(self, dataset: Dict, gene: str) -> Dict:
        expression = dataset.get('expression')
        gene_mapping = dataset.get('genes', {})
        groups = dataset.get('groups', {})
        
        if expression is None or expression.empty:
            return {'error': 'No expression data'}
        
        disease_samples = groups.get('disease', [])
        control_samples = groups.get('control', [])
        
        if len(disease_samples) < 2 or len(control_samples) < 2:
            return {'error': 'Insufficient samples for comparison'}
        
        disease_expr = self._get_gene_expression(expression, gene_mapping, gene, disease_samples)
        control_expr = self._get_gene_expression(expression, gene_mapping, gene, control_samples)
        
        if disease_expr is None or control_expr is None:
            return {'error': f'Gene {gene} not found in dataset'}
        
        disease_values = disease_expr.dropna().values.astype(float)
        control_values = control_expr.dropna().values.astype(float)
        
        if len(disease_values) < 2 or len(control_values) < 2:
            return {'error': 'Insufficient valid expression values'}
        
        disease_mean = np.mean(disease_values)
        control_mean = np.mean(control_values)
        
        # Check if log scale
        is_log = np.max(control_values) < 50 and np.min(control_values) > -10
        
        if is_log:
            log2_fc = disease_mean - control_mean
        else:
            log2_fc = np.log2(disease_mean / control_mean) if control_mean > 0 and disease_mean > 0 else 0
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t_stat, p_value = stats.ttest_ind(disease_values, control_values)
        
        if np.isnan(p_value):
            p_value = 1.0
        
        direction = 'up' if log2_fc > 0 else 'down'
        significant = abs(log2_fc) >= self.log2_threshold and p_value < self.pvalue_threshold
        
        return {
            'gene': gene,
            'log2_fc': round(log2_fc, 3),
            'p_value': round(p_value, 6),
            'disease_mean': round(disease_mean, 3),
            'control_mean': round(control_mean, 3),
            'disease_n': len(disease_values),
            'control_n': len(control_values),
            'direction': direction,
            'significant': significant,
            'disease_values': disease_values,
            'control_values': control_values,
        }
    
    def analyze_coexpression(self, dataset: Dict, genes: List[str]) -> Dict:
        expression = dataset.get('expression')
        gene_mapping = dataset.get('genes', {})
        groups = dataset.get('groups', {})
        
        if expression is None:
            return {'error': 'No expression data'}
        
        all_samples = list(expression.columns)
        
        # Get individual gene results
        gene_results = {}
        gene_expressions = {}
        
        for gene in genes:
            result = self.analyze_gene(dataset, gene)
            gene_results[gene] = result
            
            if 'error' not in result:
                expr = self._get_gene_expression(expression, gene_mapping, gene, all_samples)
                if expr is not None:
                    gene_expressions[gene] = expr
        
        # Calculate correlations
        correlations = {}
        gene_list = list(gene_expressions.keys())
        
        for i, gene1 in enumerate(gene_list):
            for gene2 in gene_list[i+1:]:
                expr1 = gene_expressions[gene1].dropna()
                expr2 = gene_expressions[gene2].dropna()
                common = expr1.index.intersection(expr2.index)
                
                if len(common) >= 5:
                    r, p = stats.pearsonr(
                        expr1.loc[common].values.astype(float),
                        expr2.loc[common].values.astype(float)
                    )
                    correlations[f"{gene1} vs {gene2}"] = {
                        'r': round(r, 3),
                        'p': round(p, 6),
                        'n': len(common)
                    }
        
        return {
            'genes': gene_results,
            'correlations': correlations,
            'gene_expressions': gene_expressions,
            'groups': groups,
        }


# ============ Initialize ============

@st.cache_resource
def get_fetcher():
    return GEOFetcher()

@st.cache_resource
def get_analyzer():
    return ExpressionAnalyzer()

@st.cache_resource
def get_parser():
    return QueryParser()


# ============ UI Components ============

def show_gene_result(gene: str, result: Dict, show_plot: bool = True):
    """Display result for a single gene."""
    if 'error' in result:
        st.warning(f"**{gene}**: {result['error']}")
        return
    
    direction_emoji = "🔺" if result['direction'] == 'up' else "🔻"
    sig_badge = "✅ Significant" if result['significant'] else "➖ Not significant"
    
    if result['significant']:
        css_class = "result-up" if result['direction'] == 'up' else "result-down"
    else:
        css_class = "result-ns"
    
    fold_change = 2 ** abs(result['log2_fc'])
    direction_text = "higher" if result['direction'] == 'up' else "lower"
    
    st.markdown(f"""
    <div class="{css_class}">
        <h4>{direction_emoji} {gene}</h4>
        <p><strong>Log2 Fold Change:</strong> {result['log2_fc']:.2f} ({fold_change:.1f}x {direction_text} in disease)</p>
        <p><strong>P-value:</strong> {result['p_value']:.4f} | {sig_badge}</p>
        <p><small>Disease: {result['disease_mean']:.2f} (n={result['disease_n']}) | Control: {result['control_mean']:.2f} (n={result['control_n']})</small></p>
    </div>
    """, unsafe_allow_html=True)
    
    if show_plot and 'disease_values' in result:
        fig = go.Figure()
        fig.add_trace(go.Box(y=result['control_values'], name='Control', marker_color='#3b82f6'))
        fig.add_trace(go.Box(y=result['disease_values'], name='Disease', marker_color='#ef4444'))
        fig.update_layout(
            title=f'{gene} Expression',
            yaxis_title='Expression Level',
            showlegend=False,
            height=300,
        )
        st.plotly_chart(fig, use_container_width=True)


def show_correlation_plot(gene1: str, gene2: str, expr1: pd.Series, expr2: pd.Series, groups: Dict):
    """Show scatter plot of two genes."""
    common = expr1.dropna().index.intersection(expr2.dropna().index)
    
    data = []
    for sample in common:
        group = 'Disease' if sample in groups.get('disease', []) else (
            'Control' if sample in groups.get('control', []) else 'Other')
        data.append({
            'sample': sample,
            gene1: float(expr1[sample]),
            gene2: float(expr2[sample]),
            'Group': group
        })
    
    df = pd.DataFrame(data)
    
    fig = px.scatter(
        df, x=gene1, y=gene2, color='Group',
        color_discrete_map={'Control': '#3b82f6', 'Disease': '#ef4444', 'Other': '#9ca3af'},
        hover_name='sample',
        trendline='ols'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)


# ============ Main App ============

def main():
    # Header
    st.markdown('<p class="main-header">🧬 Omics Analyzer</p>', unsafe_allow_html=True)
    st.markdown("Analyze gene expression from public datasets using natural language")
    
    # Sidebar
    with st.sidebar:
        st.header("📖 How to Use")
        st.markdown("""
        **1. Search for datasets** by disease/tissue
        
        **2. Select genes** to analyze
        
        **3. View results** - differential expression and co-expression
        
        ---
        
        **Example queries:**
        - "IPF lung datasets"
        - "LPAR1 in pulmonary fibrosis"
        - "LPAR1 and IL11RA in IPF"
        
        ---
        
        **Interpreting results:**
        - 🔺 **Upregulated**: Higher in disease
        - 🔻 **Downregulated**: Lower in disease
        - ✅ **Significant**: |log2FC| ≥ 1 AND p < 0.05
        """)
    
    # Initialize
    fetcher = get_fetcher()
    analyzer = get_analyzer()
    parser = get_parser()
    
    # Main input
    st.markdown("---")
    
    query = st.text_input(
        "🔍 What would you like to analyze?",
        placeholder="e.g., 'Check LPAR1 and IL11RA expression in IPF lung datasets'",
        help="Enter a disease, genes, or both"
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("IPF + LPAR1", use_container_width=True):
            st.session_state['query'] = "LPAR1 in IPF"
            st.rerun()
    with col2:
        if st.button("IPF + IL11RA", use_container_width=True):
            st.session_state['query'] = "IL11RA in IPF"
            st.rerun()
    with col3:
        if st.button("LPAR1 + IL11RA co-expression", use_container_width=True):
            st.session_state['query'] = "LPAR1 and IL11RA in IPF"
            st.rerun()
    
    # Use stored query if button was clicked
    if 'query' in st.session_state and not query:
        query = st.session_state['query']
        del st.session_state['query']
    
    if query:
        parsed = parser.parse(query)
        
        st.markdown("---")
        st.subheader("📊 Analysis Results")
        
        # Show what we understood
        with st.expander("🔍 Query interpretation", expanded=False):
            st.write(f"**Disease:** {parsed['disease']}")
            st.write(f"**Tissue:** {parsed['tissue']}")
            st.write(f"**Genes:** {', '.join(parsed['genes']) if parsed['genes'] else 'None specified'}")
        
        # Get datasets
        datasets = fetcher.get_curated_ipf_datasets()
        
        # Gene input if not in query
        genes = parsed['genes']
        if not genes:
            gene_input = st.text_input(
                "Enter gene symbol(s) to analyze:",
                placeholder="e.g., LPAR1, IL11RA, TGFB1",
                help="Separate multiple genes with commas"
            )
            if gene_input:
                genes = [parser.normalize_gene(g.strip()) for g in gene_input.split(',') if g.strip()]
        
        if genes:
            st.markdown(f"**Analyzing:** {', '.join(genes)}")
            
            # Dataset selection
            dataset_options = {d['id']: f"{d['id']} - {d['title']} ({d['samples']} samples)" for d in datasets}
            selected_ids = st.multiselect(
                "Select datasets to analyze:",
                options=list(dataset_options.keys()),
                default=[datasets[0]['id']],
                format_func=lambda x: dataset_options[x]
            )
            
            if selected_ids and st.button("🚀 Run Analysis", type="primary"):
                for dataset_id in selected_ids:
                    st.markdown(f"### 📁 {dataset_id}")
                    
                    dataset = fetcher.fetch_dataset(dataset_id)
                    
                    if dataset is None:
                        st.error(f"Could not load {dataset_id}")
                        continue
                    
                    n_disease = len(dataset['groups'].get('disease', []))
                    n_control = len(dataset['groups'].get('control', []))
                    st.caption(f"Samples: {n_disease} disease, {n_control} control")
                    
                    if len(genes) == 1:
                        # Single gene analysis
                        result = analyzer.analyze_gene(dataset, genes[0])
                        show_gene_result(genes[0], result)
                    
                    else:
                        # Co-expression analysis
                        coexp = analyzer.analyze_coexpression(dataset, genes)
                        
                        # Show individual gene results
                        st.markdown("#### Individual Gene Results")
                        cols = st.columns(len(genes))
                        for i, gene in enumerate(genes):
                            with cols[i]:
                                if gene in coexp['genes']:
                                    show_gene_result(gene, coexp['genes'][gene], show_plot=False)
                        
                        # Show correlations
                        if coexp['correlations']:
                            st.markdown("#### Gene Correlations")
                            for pair, corr in coexp['correlations'].items():
                                r = corr['r']
                                strength = "strong" if abs(r) > 0.5 else "moderate" if abs(r) > 0.3 else "weak"
                                direction = "positive" if r > 0 else "negative"
                                sig = "✅" if corr['p'] < 0.05 else "➖"
                                
                                st.write(f"**{pair}**: r = {r:.3f} ({strength} {direction}) | p = {corr['p']:.4f} {sig}")
                            
                            # Show correlation plot for first pair
                            if len(genes) >= 2:
                                gene1, gene2 = genes[0], genes[1]
                                if gene1 in coexp['gene_expressions'] and gene2 in coexp['gene_expressions']:
                                    st.markdown(f"#### {gene1} vs {gene2} Scatter Plot")
                                    show_correlation_plot(
                                        gene1, gene2,
                                        coexp['gene_expressions'][gene1],
                                        coexp['gene_expressions'][gene2],
                                        coexp['groups']
                                    )
                    
                    st.markdown("---")
        
        else:
            # Just show datasets
            st.markdown("### Available IPF Datasets")
            for d in datasets:
                st.markdown(f"""
                <div class="dataset-card">
                    <strong>{d['id']}</strong>: {d['title']}<br>
                    <small>{d['summary']}</small><br>
                    <small>📊 {d['samples']} samples</small>
                </div>
                """, unsafe_allow_html=True)
            
            st.info("👆 Enter gene names above to analyze their expression in these datasets")
    
    else:
        # Welcome state
        st.markdown("### 👋 Welcome!")
        st.markdown("""
        This tool helps you analyze gene expression from public datasets like NCBI GEO.
        
        **Try one of these example queries:**
        """)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            - "Check LPAR1 in IPF"
            - "IL11RA expression in lung fibrosis"
            - "Find IPF datasets"
            """)
        with col2:
            st.markdown("""
            - "LPAR1 and IL11RA in IPF" (co-expression)
            - "TGFB1 in pulmonary fibrosis"
            - "COL1A1 and ACTA2 in IPF"
            """)


if __name__ == "__main__":
    main()
