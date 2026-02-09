"""
Dual-Image Super-Resolution Demo Web App
Streamlit-based frontend for comparing DualEDSR vs SingleEDSR
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import cv2
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.dual_edsr import DualEDSR, SingleEDSR
from utils.metrics import calculate_psnr, calculate_ssim


# Page configuration
st.set_page_config(
    page_title="Dual-SR Demo",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #9ca3af;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #374151;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #10b981;
    }
    .metric-label {
        font-size: 0.875rem;
        color: #9ca3af;
        margin-bottom: 0.5rem;
    }
    .improvement-positive {
        color: #10b981;
        font-size: 0.875rem;
    }
    .improvement-negative {
        color: #ef4444;
        font-size: 0.875rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #ffffff;
        margin: 2rem 0 1rem 0;
    }
    .image-label {
        text-align: center;
        color: #9ca3af;
        font-size: 0.875rem;
        margin-top: 0.5rem;
    }
    .success-box {
        background-color: #065f46;
        border: 1px solid #10b981;
        border-radius: 8px;
        padding: 1rem;
        color: #d1fae5;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load both trained models."""
    device = torch.device('cpu')
    
    # Load DualEDSR
    dual_model = DualEDSR(num_features=64, num_residual_blocks=16, scale=4)
    dual_checkpoint = torch.load('checkpoints/best_model.pth', map_location=device, weights_only=False)
    dual_model.load_state_dict(dual_checkpoint['model_state_dict'])
    dual_model.eval()
    
    # Load SingleEDSR
    single_model = SingleEDSR(num_features=64, num_residual_blocks=16, scale=4)
    single_checkpoint = torch.load('checkpoints_single/best_model.pth', map_location=device, weights_only=False)
    single_model.load_state_dict(single_checkpoint['model_state_dict'])
    single_model.eval()
    
    return dual_model, single_model, device


def create_lr_pair(hr_image, scale=4, blur_sigma=1.5):
    """Create LR1 (bicubic) and LR2 (blur+bicubic) from HR image."""
    h, w = hr_image.shape[:2]
    
    # Ensure dimensions are divisible by scale
    new_h = (h // scale) * scale
    new_w = (w // scale) * scale
    hr_image = hr_image[:new_h, :new_w]
    
    lr_size = (new_w // scale, new_h // scale)
    
    hr_pil = Image.fromarray(hr_image)
    
    # LR1: Pure bicubic downsampling
    lr1 = np.array(hr_pil.resize(lr_size, Image.BICUBIC))
    
    # LR2: Gaussian blur + bicubic downsampling
    blurred = cv2.GaussianBlur(hr_image, (0, 0), blur_sigma)
    lr2 = np.array(Image.fromarray(blurred).resize(lr_size, Image.BICUBIC))
    
    return lr1, lr2, hr_image  # Return cropped HR too


def run_super_resolution(lr1, lr2, dual_model, single_model, device):
    """Run both models and return SR results."""
    # Prepare tensors
    lr1_t = torch.from_numpy(lr1).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    lr2_t = torch.from_numpy(lr2).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    
    lr1_t = lr1_t.to(device)
    lr2_t = lr2_t.to(device)
    
    with torch.no_grad():
        # DualEDSR
        sr_dual = dual_model(lr1_t, lr2_t)
        sr_dual = torch.clamp(sr_dual, 0, 1)
        
        # SingleEDSR
        sr_single = single_model(lr1_t)
        sr_single = torch.clamp(sr_single, 0, 1)
    
    # Convert to numpy
    sr_dual_np = (sr_dual[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    sr_single_np = (sr_single[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    
    return sr_dual_np, sr_single_np


def main():
    # Header
    st.markdown('<p class="main-header">🔬 Dual-Image Super-Resolution Demo</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Comparing <span style="color: #10b981;">Baseline EDSR</span> vs <span style="color: #8b5cf6;">Dual-Branch EDSR</span> on satellite imagery</p>', unsafe_allow_html=True)
    
    # Load models
    try:
        dual_model, single_model, device = load_models()
        st.markdown(f'<div class="success-box">✅ Loaded Single EDSR from checkpoints_single/best_model.pth</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="success-box">✅ Loaded Dual EDSR from checkpoints/best_model.pth</div>', unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown("## Controls")
        st.markdown("### Upload an HR Image")
        
        uploaded_file = st.file_uploader(
            "Drag and drop file here",
            type=['png', 'jpg', 'jpeg'],
            help="Limit 200MB per file • PNG, JPG, JPEG"
        )
        
        if uploaded_file:
            st.markdown(f"📄 **{uploaded_file.name}**")
            st.markdown(f"*{uploaded_file.size / 1024:.1f}KB*")
            
            # Load image
            hr_image = np.array(Image.open(uploaded_file).convert('RGB'))
            st.markdown(f'<span style="color: #10b981;">Image Shape: {hr_image.shape}</span>', unsafe_allow_html=True)
            
            # Run button
            run_sr = st.button("🚀 Run Super-Resolution", type="primary", use_container_width=True)
        else:
            hr_image = None
            run_sr = False
    
    # Main content
    if hr_image is not None:
        # Create LR pair (also crops HR to be divisible by 4)
        lr1, lr2, hr_cropped = create_lr_pair(hr_image)
        
        # Section 1: Generated Inputs
        st.markdown('<p class="section-header">1. Generated Inputs</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(lr1, width="stretch")
            st.markdown('<p class="image-label">LR1: Bicubic Downsampling (4×)</p>', unsafe_allow_html=True)
        with col2:
            st.image(lr2, width="stretch")
            st.markdown('<p class="image-label">LR2: Gaussian Blur + Bicubic (4×)</p>', unsafe_allow_html=True)
        
        if run_sr:
            with st.spinner("Running super-resolution..."):
                sr_dual, sr_single = run_super_resolution(lr1, lr2, dual_model, single_model, device)
            
            # Calculate PSNR (use cropped HR)
            hr_norm = hr_cropped.astype(np.float32) / 255.0
            sr_dual_norm = sr_dual.astype(np.float32) / 255.0
            sr_single_norm = sr_single.astype(np.float32) / 255.0
            
            psnr_dual = calculate_psnr(sr_dual_norm, hr_norm)
            psnr_single = calculate_psnr(sr_single_norm, hr_norm)
            
            # Section 2: Results & Metrics
            st.markdown('<p class="section-header">2. Results & Metrics</p>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Baseline EDSR (PSNR)**")
                st.markdown(f'<p class="metric-value">{psnr_single:.2f} dB</p>', unsafe_allow_html=True)
            
            with col2:
                st.markdown("**Dual-Branch EDSR (PSNR)**")
                st.markdown(f'<p class="metric-value">{psnr_dual:.2f} dB</p>', unsafe_allow_html=True)
                improvement = psnr_dual - psnr_single
                if improvement >= 0:
                    st.markdown(f'<p class="improvement-positive">↑ +{improvement:.2f} dB</p>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<p class="improvement-negative">↓ {improvement:.2f} dB</p>', unsafe_allow_html=True)
            
            # Section 3: Interactive Comparison
            st.markdown('<p class="section-header">3. Interactive Comparison</p>', unsafe_allow_html=True)
            st.markdown("*Slide to see the difference between Baseline and Dual Model*")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Baseline EDSR**")
                st.image(sr_single, width="stretch")
            with col2:
                st.markdown("**Dual EDSR**")
                st.image(sr_dual, width="stretch")
            
            # Section 4: Ground Truth Comparison
            st.markdown('<p class="section-header">4. Ground Truth Comparison</p>', unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(hr_cropped, width="stretch")
                st.markdown('<p class="image-label">Original HR</p>', unsafe_allow_html=True)
            with col2:
                st.image(sr_single, width="stretch")
                st.markdown(f'<p class="image-label">Single EDSR ({psnr_single:.2f} dB)</p>', unsafe_allow_html=True)
            with col3:
                st.image(sr_dual, width="stretch")
                st.markdown(f'<p class="image-label">Dual EDSR ({psnr_dual:.2f} dB)</p>', unsafe_allow_html=True)
    else:
        st.info("👈 Upload an HR image to get started")


if __name__ == "__main__":
    main()
