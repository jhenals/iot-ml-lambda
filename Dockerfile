# 1. Start from official AWS base image
FROM public.ecr.aws/lambda/python:3.12

# 2. Copy requirements
COPY requirements.txt ${LAMBDA_TASK_ROOT}

# 3. Install ALL dependencies into the task root
RUN pip install --no-cache-dir -r requirements.txt --target "${LAMBDA_TASK_ROOT}"

# 4. Copy your application code
COPY lambda_function.py weather_ml.py trail_vibe_model_v2.pkl ${LAMBDA_TASK_ROOT}/

# 5. Set the handler
CMD [ "lambda_function.lambda_handler" ]