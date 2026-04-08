#!/bin/bash
# ============================================================
# Deployment Script for Intent Classification API
# Supports: Local Docker, AWS ECR + ECS/Fargate
# ============================================================

set -e

# Configuration (override via environment variables)
APP_NAME="${APP_NAME:-intent-classifier}"
AWS_REGION="${AWS_REGION:-us-east-1}"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text 2>/dev/null || echo '')}"
ECR_REPO="${ECR_REPO:-$APP_NAME}"
ECS_CLUSTER="${ECS_CLUSTER:-$APP_NAME-cluster}"
ECS_SERVICE="${ECS_SERVICE:-$APP_NAME-service}"
ECS_TASK_FAMILY="${ECS_TASK_FAMILY:-$APP_NAME-task}"
CONTAINER_PORT=8000
CPU="${CPU:-256}"
MEMORY="${MEMORY:-512}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_usage() {
    echo "Usage: $0 <command>"
    echo ""
    echo "Commands:"
    echo "  build         Build Docker image locally"
    echo "  run           Run container locally"
    echo "  stop          Stop local container"
    echo "  push          Push image to AWS ECR"
    echo "  deploy        Deploy to AWS ECS/Fargate"
    echo "  full          Build, push, and deploy to AWS"
    echo "  logs          View local container logs"
    echo "  status        Check AWS ECS service status"
    echo ""
    echo "Environment variables:"
    echo "  AWS_REGION       AWS region (default: us-east-1)"
    echo "  AWS_ACCOUNT_ID   AWS account ID (auto-detected)"
    echo "  ECR_REPO         ECR repository name (default: intent-classifier)"
    echo "  ECS_CLUSTER      ECS cluster name (default: intent-classifier-cluster)"
    echo "  CPU              Task CPU units (default: 256)"
    echo "  MEMORY           Task memory MB (default: 512)"
}

check_docker() {
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}Error: Docker is not installed${NC}"
        exit 1
    fi
}

check_aws_cli() {
    if ! command -v aws &> /dev/null; then
        echo -e "${RED}Error: AWS CLI is not installed${NC}"
        exit 1
    fi
    if [ -z "$AWS_ACCOUNT_ID" ]; then
        echo -e "${RED}Error: Could not determine AWS Account ID. Configure AWS CLI or set AWS_ACCOUNT_ID${NC}"
        exit 1
    fi
}

check_models() {
    if [ ! -d "models" ] || [ ! -f "models/classifier.joblib" ]; then
        echo -e "${YELLOW}Warning: Model not found. Training now...${NC}"
        cd src && python train.py --generate-data && cd ..
    fi
}

build() {
    echo -e "${GREEN}Building Docker image...${NC}"
    check_docker
    check_models
    docker build -t $APP_NAME:latest .
    echo -e "${GREEN}✓ Image built: $APP_NAME:latest${NC}"
}

run_local() {
    echo -e "${GREEN}Running container locally...${NC}"
    check_docker
    
    # Stop existing container if running
    docker stop $APP_NAME 2>/dev/null || true
    docker rm $APP_NAME 2>/dev/null || true
    
    docker run -d \
        --name $APP_NAME \
        -p $CONTAINER_PORT:$CONTAINER_PORT \
        $APP_NAME:latest
    
    echo -e "${GREEN}✓ Container running at http://localhost:$CONTAINER_PORT${NC}"
    echo "  Health check: curl http://localhost:$CONTAINER_PORT/health"
    echo "  View logs: $0 logs"
    echo "  Stop: $0 stop"
}

stop_local() {
    echo -e "${GREEN}Stopping local container...${NC}"
    docker stop $APP_NAME 2>/dev/null || true
    docker rm $APP_NAME 2>/dev/null || true
    echo -e "${GREEN}✓ Container stopped${NC}"
}

view_logs() {
    echo -e "${GREEN}Container logs:${NC}"
    docker logs -f $APP_NAME
}

push_to_ecr() {
    echo -e "${GREEN}Pushing to AWS ECR...${NC}"
    check_docker
    check_aws_cli
    
    ECR_URI="$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPO"
    
    # Create ECR repository if it doesn't exist
    aws ecr describe-repositories --repository-names $ECR_REPO --region $AWS_REGION 2>/dev/null || \
        aws ecr create-repository --repository-name $ECR_REPO --region $AWS_REGION
    
    # Login to ECR
    aws ecr get-login-password --region $AWS_REGION | \
        docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com
    
    # Tag and push
    docker tag $APP_NAME:latest $ECR_URI:latest
    docker push $ECR_URI:latest
    
    echo -e "${GREEN}✓ Image pushed to $ECR_URI:latest${NC}"
}

create_task_definition() {
    ECR_URI="$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPO"
    
    cat > /tmp/task-definition.json << EOF
{
    "family": "$ECS_TASK_FAMILY",
    "networkMode": "awsvpc",
    "requiresCompatibilities": ["FARGATE"],
    "cpu": "$CPU",
    "memory": "$MEMORY",
    "executionRoleArn": "arn:aws:iam::$AWS_ACCOUNT_ID:role/ecsTaskExecutionRole",
    "containerDefinitions": [
        {
            "name": "$APP_NAME",
            "image": "$ECR_URI:latest",
            "portMappings": [
                {
                    "containerPort": $CONTAINER_PORT,
                    "protocol": "tcp"
                }
            ],
            "essential": true,
            "healthCheck": {
                "command": ["CMD-SHELL", "python -c \"import httpx; httpx.get('http://localhost:$CONTAINER_PORT/health', timeout=5)\" || exit 1"],
                "interval": 30,
                "timeout": 10,
                "retries": 3,
                "startPeriod": 60
            },
            "logConfiguration": {
                "logDriver": "awslogs",
                "options": {
                    "awslogs-group": "/ecs/$APP_NAME",
                    "awslogs-region": "$AWS_REGION",
                    "awslogs-stream-prefix": "ecs",
                    "awslogs-create-group": "true"
                }
            }
        }
    ]
}
EOF
    
    aws ecs register-task-definition \
        --cli-input-json file:///tmp/task-definition.json \
        --region $AWS_REGION
    
    rm /tmp/task-definition.json
}

deploy_to_ecs() {
    echo -e "${GREEN}Deploying to AWS ECS/Fargate...${NC}"
    check_aws_cli
    
    # Create task definition
    echo "Registering task definition..."
    create_task_definition
    
    # Check if cluster exists, create if not
    aws ecs describe-clusters --clusters $ECS_CLUSTER --region $AWS_REGION | grep -q "ACTIVE" || \
        aws ecs create-cluster --cluster-name $ECS_CLUSTER --region $AWS_REGION
    
    # Check if service exists
    SERVICE_EXISTS=$(aws ecs describe-services --cluster $ECS_CLUSTER --services $ECS_SERVICE --region $AWS_REGION 2>/dev/null | grep -c "ACTIVE" || echo "0")
    
    if [ "$SERVICE_EXISTS" -gt "0" ]; then
        # Update existing service
        echo "Updating existing service..."
        aws ecs update-service \
            --cluster $ECS_CLUSTER \
            --service $ECS_SERVICE \
            --task-definition $ECS_TASK_FAMILY \
            --force-new-deployment \
            --region $AWS_REGION
    else
        # Create new service
        echo "Creating new service..."
        echo -e "${YELLOW}Note: You need to configure VPC, subnets, and security groups.${NC}"
        echo "Example command:"
        echo "  aws ecs create-service \\"
        echo "    --cluster $ECS_CLUSTER \\"
        echo "    --service-name $ECS_SERVICE \\"
        echo "    --task-definition $ECS_TASK_FAMILY \\"
        echo "    --desired-count 1 \\"
        echo "    --launch-type FARGATE \\"
        echo "    --network-configuration 'awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx],assignPublicIp=ENABLED}' \\"
        echo "    --region $AWS_REGION"
    fi
    
    echo -e "${GREEN}✓ Deployment initiated${NC}"
}

check_status() {
    echo -e "${GREEN}ECS Service Status:${NC}"
    check_aws_cli
    
    aws ecs describe-services \
        --cluster $ECS_CLUSTER \
        --services $ECS_SERVICE \
        --region $AWS_REGION \
        --query 'services[0].{Status:status,Running:runningCount,Desired:desiredCount,Pending:pendingCount}'
}

full_deploy() {
    build
    push_to_ecr
    deploy_to_ecs
}

# Main command handler
case "${1:-}" in
    build)
        build
        ;;
    run)
        run_local
        ;;
    stop)
        stop_local
        ;;
    logs)
        view_logs
        ;;
    push)
        build
        push_to_ecr
        ;;
    deploy)
        deploy_to_ecs
        ;;
    full)
        full_deploy
        ;;
    status)
        check_status
        ;;
    *)
        print_usage
        exit 1
        ;;
esac
