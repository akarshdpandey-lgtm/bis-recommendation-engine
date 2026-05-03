"""
Streamlit UI for BIS Standards Recommendation Engine.
Run: streamlit run src/app.py
"""

import streamlit as st
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_pipeline import BISRAGPipeline


@st.cache_resource
def load_pipeline():
    """Load the RAG pipeline (cached)."""
    return BISRAGPipeline(use_llm=False)


def main():
    st.set_page_config(
        page_title="BIS Standards Recommender",
        page_icon="🏗️",
        layout="wide"
    )
    
    st.title("🏗️ BIS Standards Recommendation Engine")
    st.markdown(
        "**Helping MSEs identify relevant BIS standards in seconds!**"
    )
    
    # Sidebar
    st.sidebar.header("About")
    st.sidebar.info(
        "This tool helps Micro and Small Enterprises (MSEs) "
        "quickly identify which Bureau of Indian Standards (BIS) "
        "apply to their building material products."
    )
    
    st.sidebar.header("Settings")
    top_k = st.sidebar.slider("Number of recommendations", 1, 10, 5)
    
    # Main content
    st.header("Enter Your Product Description")
    
    # Example queries
    examples = [
        "We manufacture 53 grade OPC cement for building construction",
        "TMT steel reinforcement bars for concrete structures",
        "Ready mixed concrete for commercial buildings",
        "Burnt clay bricks for residential construction",
        "Fine aggregate sand for plastering work"
    ]
    
    selected_example = st.selectbox(
        "Try an example:",
        ["Custom query..."] + examples
    )
    
    if selected_example != "Custom query...":
        query = st.text_area("Product Description", value=selected_example,
                             height=100)
    else:
        query = st.text_area(
            "Product Description",
            placeholder="Describe your product (e.g., 'We manufacture "
                        "43 grade Portland cement for general construction')",
            height=100
        )
    
    if st.button("🔍 Find Relevant Standards", type="primary"):
        if query:
            with st.spinner("Searching BIS standards..."):
                pipeline = load_pipeline()
                result = pipeline.process_query(query, top_k=top_k)
            
            st.success(
                f"Found {len(result['retrieved_standards'])} relevant "
                f"standards in {result['latency_seconds']:.2f}s"
            )
            
            # Display detected category
            if result.get('detected_category'):
                st.info(
                    f"📁 Detected Category: **{result['detected_category']}**"
                )
            
            # Display results
            st.header("📋 Recommended BIS Standards")
            
            for i, std in enumerate(result.get('standard_details', []), 1):
                with st.expander(
                    f"#{i} - {std['standard_number']}: {std['title'][:80]}",
                    expanded=(i <= 3)
                ):
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        st.markdown(f"**Standard:** {std['standard_number']}")
                        st.markdown(f"**Title:** {std['title']}")
                        st.markdown(f"**Category:** {std['category']}")
                        if std.get('description'):
                            st.markdown(f"**Description:** {std['description'][:300]}...")
                        if std.get('keywords'):
                            st.markdown(
                                f"**Keywords:** {', '.join(std['keywords'][:8])}"
                            )
                    
                    with col2:
                        score = std.get('relevance_score', 0)
                        st.metric("Relevance", f"{score:.1%}")
            
            # Display rationale
            if result.get('rationale'):
                st.header("💡 Rationale")
                st.markdown(result['rationale'])
        else:
            st.warning("Please enter a product description.")


if __name__ == "__main__":
    main()