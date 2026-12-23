"""
WSGI Entry Point for EcoScrap Production Deployment.
Used by Gunicorn, uWSGI, Render, Railway, PythonAnywhere, etc.
"""
import os
# Cap native BLAS/OpenMP/ONNX thread pools before imports to prevent OOM on shared free-tier Linux hosts
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
from app import create_app

app = create_app()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
