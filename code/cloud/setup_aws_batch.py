"""Idempotent AWS Batch + CodeBuild + ECR + S3 setup & teardown for scrollprize in us-east-2.

Follows AGENTS.md strictly:
- Zero-idle AWS Batch (minvCpus=0, maxvCpus=8) in default public VPC ($0 NAT Gateway cost)
- Separate queues: train-ondemand (EC2 On-Demand) and infer-spot (SPOT_CAPACITY_OPTIMIZED)
- S3 lifecycle: tmp/ expires in 14 days; abort incomplete multipart uploads in 2 days
- ECR lifecycle: keep last 2 tagged images; expire untagged after 1 day
- CloudWatch Logs retention: 14 days
- Hard job timeouts (attemptDurationSeconds) on all job definitions
"""

import argparse
import json
import time
import zipfile
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[2]
REGION = "us-east-2"
PROFILE = "agent-workspace"
ACCOUNT = "683642083856"
BUCKET = f"scrollprize-ml-{ACCOUNT}-use2"
ECR_REPO = "scrollprize-gpu"
CB_PROJECT = "scrollprize-build"
LOG_GROUP_BATCH = "/aws/batch/scrollprize"
LOG_GROUP_CB = f"/aws/codebuild/{CB_PROJECT}"

SUBNETS = ["subnet-0ca371bce2b816da0", "subnet-0ee002bfd0f7ca7d3", "subnet-05b53154a224f1b29"]
VPC_ID = "vpc-088bcbc323cbc5689"


def sess():
    return boto3.Session(profile_name=PROFILE, region_name=REGION)


def ensure_bucket(s):
    s3 = s.client("s3")
    try:
        s3.head_bucket(Bucket=BUCKET)
        print(f"  [S3] Exists: s3://{BUCKET}")
    except ClientError:
        s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
        print(f"  [S3] Created: s3://{BUCKET}")

    s3.put_public_access_block(
        Bucket=BUCKET,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    s3.put_bucket_ownership_controls(
        Bucket=BUCKET,
        OwnershipControls={"Rules": [{"ObjectOwnership": "BucketOwnerEnforced"}]},
    )
    tls_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "DenyInsecureTransport",
                "Effect": "Deny",
                "Principal": "*",
                "Action": "s3:*",
                "Resource": [f"arn:aws:s3:::{BUCKET}", f"arn:aws:s3:::{BUCKET}/*"],
                "Condition": {"Bool": {"aws:SecureTransport": "false"}},
            }
        ],
    }
    s3.put_bucket_policy(Bucket=BUCKET, Policy=json.dumps(tls_policy))
    print("  [S3] Locked down: BlockAllPublicAccess=True, BucketOwnerEnforced (no ACLs), TLS-only policy")
    s3.put_bucket_lifecycle_configuration(
        Bucket=BUCKET,
        LifecycleConfiguration={
            "Rules": [
                {
                    "ID": "expire-tmp-14d",
                    "Filter": {"Prefix": "tmp/"},
                    "Status": "Enabled",
                    "Expiration": {"Days": 14},
                },
                {
                    "ID": "abort-incomplete-multipart-2d",
                    "Filter": {"Prefix": ""},
                    "Status": "Enabled",
                    "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 2},
                },
            ]
        },
    )
    print("  [S3] Applied lifecycle: tmp/ expire 14d + abort multipart 2d")


def ensure_ecr(s):
    ecr = s.client("ecr")
    try:
        uri = ecr.describe_repositories(repositoryNames=[ECR_REPO])["repositories"][0]["repositoryUri"]
        print(f"  [ECR] Exists: {uri}")
    except ClientError:
        uri = ecr.create_repository(repositoryName=ECR_REPO)["repository"]["repositoryUri"]
        print(f"  [ECR] Created: {uri}")

    policy = {
        "rules": [
            {
                "rulePriority": 1,
                "description": "Expire untagged images after 1 day",
                "selection": {"tagStatus": "untagged", "countType": "sinceImagePushed", "countUnit": "days", "countNumber": 1},
                "action": {"type": "expire"},
            },
            {
                "rulePriority": 2,
                "description": "Keep only last 2 tagged images",
                "selection": {"tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 2},
                "action": {"type": "expire"},
            },
        ]
    }
    ecr.put_lifecycle_policy(repositoryName=ECR_REPO, lifecyclePolicyText=json.dumps(policy))
    print("  [ECR] Applied lifecycle: keep last 2 tagged, expire untagged in 1d")
    return uri


def ensure_log_group(s, name):
    logs = s.client("logs")
    try:
        logs.create_log_group(logGroupName=name)
        print(f"  [Logs] Created: {name}")
    except ClientError as e:
        if e.response["Error"]["Code"] != "ResourceAlreadyExistsException":
            raise
    logs.put_retention_policy(logGroupName=name, retentionInDays=14)
    print(f"  [Logs] Retention 14d: {name}")


def ensure_role(iam, name, service, managed_arns, inline_policy=None):
    trust = {
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Allow", "Principal": {"Service": service}, "Action": "sts:AssumeRole"}],
    }
    try:
        arn = iam.get_role(RoleName=name)["Role"]["Arn"]
    except ClientError:
        arn = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        print(f"  [IAM] Created role: {name}")
        time.sleep(2)
    for m in managed_arns:
        iam.attach_role_policy(RoleName=name, PolicyArn=m)
    if inline_policy:
        iam.put_role_policy(RoleName=name, PolicyName="scrollprize-scoped", PolicyDocument=json.dumps(inline_policy))
    return arn


def ensure_iam(s):
    iam = s.client("iam")
    s3_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": ["s3:*"], "Resource": [f"arn:aws:s3:::{BUCKET}", f"arn:aws:s3:::{BUCKET}/*"]},
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:ListBucket"], "Resource": ["arn:aws:s3:::vesuvius-challenge-open-data", "arn:aws:s3:::vesuvius-challenge-open-data/*"]},
            {"Effect": "Allow", "Action": ["logs:CreateLogStream", "logs:PutLogEvents", "logs:CreateLogGroup"], "Resource": "*"},
            {"Effect": "Allow", "Action": ["ecr:*"], "Resource": "*"},
        ],
    }
    ec2_role = ensure_role(
        iam,
        "scrollprize-batch-ec2-role",
        "ec2.amazonaws.com",
        ["arn:aws:iam::aws:policy/service-role/AmazonEC2ContainerServiceforEC2Role"],
        s3_policy,
    )
    # Instance profile for EC2 Batch nodes
    prof_name = "scrollprize-batch-ec2-profile"
    try:
        prof_arn = iam.get_instance_profile(InstanceProfileName=prof_name)["InstanceProfile"]["Arn"]
    except ClientError:
        prof_arn = iam.create_instance_profile(InstanceProfileName=prof_name)["InstanceProfile"]["Arn"]
        iam.add_role_to_instance_profile(InstanceProfileName=prof_name, RoleName="scrollprize-batch-ec2-role")
        print(f"  [IAM] Created instance profile: {prof_name}")
        time.sleep(5)

    job_role = ensure_role(iam, "scrollprize-batch-job-role", "ecs-tasks.amazonaws.com", [], s3_policy)
    cb_role = ensure_role(iam, "scrollprize-codebuild-role", "codebuild.amazonaws.com", [], s3_policy)
    return {"ec2_profile": prof_arn, "job_role": job_role, "cb_role": cb_role, "ec2_role": ec2_role}


def ensure_security_group(s):
    ec2 = s.client("ec2")
    sgs = ec2.describe_security_groups(Filters=[{"Name": "vpc-id", "Values": [VPC_ID]}, {"Name": "group-name", "Values": ["scrollprize-batch-sg"]}])["SecurityGroups"]
    if sgs:
        return sgs[0]["GroupId"]
    sg = ec2.create_security_group(GroupName="scrollprize-batch-sg", Description="Egress-only SG for scrollprize AWS Batch GPU nodes", VpcId=VPC_ID)["GroupId"]
    print(f"  [EC2] Created egress-only security group: {sg}")
    return sg


def ensure_codebuild(s, cb_role_arn, ecr_uri):
    cb = s.client("codebuild")
    existing = cb.list_projects().get("projects", [])
    cfg = {
        "name": CB_PROJECT,
        "description": "Build x86_64 GPU Docker image for scrollprize and push to ECR",
        "source": {"type": "S3", "location": f"{BUCKET}/tmp/codebuild/source.zip", "buildspec": "code/cloud/buildspec.yml"},
        "artifacts": {"type": "NO_ARTIFACTS"},
        "environment": {
            "type": "LINUX_CONTAINER",
            "image": "aws/codebuild/standard:7.0",
            "computeType": "BUILD_GENERAL1_MEDIUM",
            "privilegedMode": True,
            "environmentVariables": [
                {"name": "ECR_REGISTRY", "value": f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com"},
                {"name": "ECR_REPO_URI", "value": ecr_uri},
                {"name": "IMAGE_TAG", "value": "latest"},
            ],
        },
        "serviceRole": cb_role_arn,
        "timeoutInMinutes": 30,
        "logsConfig": {"cloudWatchLogs": {"status": "ENABLED", "groupName": LOG_GROUP_CB}},
    }
    if CB_PROJECT in existing:
        cb.update_project(**cfg)
        print(f"  [CodeBuild] Updated project: {CB_PROJECT}")
    else:
        for attempt in range(6):
            try:
                cb.create_project(**cfg)
                print(f"  [CodeBuild] Created project: {CB_PROJECT}")
                break
            except ClientError as e:
                if "AssumeRole" in str(e) and attempt < 5:
                    print("  [CodeBuild] Waiting for IAM role propagation (5s)...", flush=True)
                    time.sleep(5)
                else:
                    raise


def ensure_batch(s, roles, sg_id, ecr_uri):
    batch = s.client("batch")
    existing_ces = {c["computeEnvironmentName"]: c for c in batch.describe_compute_environments()["computeEnvironments"]}
    ce_specs = [
        ("scrollprize-train-ondemand", "EC2", "BEST_FIT_PROGRESSIVE", ["g6.2xlarge", "g5.2xlarge", "g6e.2xlarge"]),
        ("scrollprize-infer-spot", "SPOT", "SPOT_CAPACITY_OPTIMIZED", ["g6.2xlarge", "g5.2xlarge"]),
    ]
    for name, ctype, strat, itypes in ce_specs:
        if name not in existing_ces:
            res = {
                "type": ctype,
                "allocationStrategy": strat,
                "minvCpus": 0,
                "maxvCpus": 8,
                "desiredvCpus": 0,
                "instanceTypes": itypes,
                "subnets": SUBNETS,
                "securityGroupIds": [sg_id],
                "instanceRole": roles["ec2_profile"],
            }
            if ctype == "SPOT":
                res["bidPercentage"] = 80
            batch.create_compute_environment(computeEnvironmentName=name, type="MANAGED", state="ENABLED", computeResources=res)
            print(f"  [Batch] Created compute env: {name} ({ctype}, min=0, max=8 vCPUs, {itypes})")
        else:
            print(f"  [Batch] Exists compute env: {name} ({existing_ces[name]['status']})")

    # Wait until compute environments are VALID
    for _ in range(30):
        ces = batch.describe_compute_environments(computeEnvironments=[x[0] for x in ce_specs])["computeEnvironments"]
        if all(c["status"] == "VALID" for c in ces):
            break
        time.sleep(2)

    existing_jqs = {q["jobQueueName"] for q in batch.describe_job_queues()["jobQueues"]}
    for jq_name, ce_name in [("scrollprize-train-q", "scrollprize-train-ondemand"), ("scrollprize-infer-q", "scrollprize-infer-spot")]:
        if jq_name not in existing_jqs:
            batch.create_job_queue(jobQueueName=jq_name, state="ENABLED", priority=1, computeEnvironmentOrder=[{"order": 1, "computeEnvironment": ce_name}])
            print(f"  [Batch] Created job queue: {jq_name} -> {ce_name}")
        else:
            print(f"  [Batch] Exists job queue: {jq_name}")

    # Register smoke-test job definition with strict 20-minute hard timeout
    batch.register_job_definition(
        jobDefinitionName="scrollprize-smoke",
        type="container",
        timeout={"attemptDurationSeconds": 1200},
        retryStrategy={"attempts": 1},
        containerProperties={
            "image": f"{ecr_uri}:latest",
            "jobRoleArn": roles["job_role"],
            "resourceRequirements": [
                {"type": "VCPU", "value": "8"},
                {"type": "MEMORY", "value": "28000"},
                {"type": "GPU", "value": "1"},
            ],
            "command": ["code/cloud/smoke_job.py", "--bucket", BUCKET, "--region", REGION],
            "linuxParameters": {"sharedMemorySize": 8192},
            "logConfiguration": {"logDriver": "awslogs", "options": {"awslogs-group": LOG_GROUP_BATCH, "awslogs-region": REGION, "awslogs-stream-prefix": "smoke"}},
        },
    )
    print("  [Batch] Registered job definition: scrollprize-smoke (timeout=1200s, 1 GPU / 8 vCPU)")


def build_and_push_image(s):
    """Zip minimal code/ directory into s3://<bucket>/tmp/codebuild/source.zip and run CodeBuild."""
    zip_path = ROOT / "outputs/cloud_source.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((ROOT / "code").rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and (p.suffix in (".py", ".yml", ".yaml", ".sh", ".json") or p.name == "Dockerfile"):
                zf.write(p, p.relative_to(ROOT))
    print(f"  [CodeBuild] Packed {zip_path.stat().st_size // 1024} KB source archive -> s3://{BUCKET}/tmp/codebuild/source.zip")
    s.client("s3").upload_file(str(zip_path), BUCKET, "tmp/codebuild/source.zip")
    cb = s.client("codebuild")
    bid = cb.start_build(projectName=CB_PROJECT)["build"]["id"]
    print(f"  [CodeBuild] Started build: {bid}", flush=True)
    while True:
        b = cb.batch_get_builds(ids=[bid])["builds"][0]
        st = b["buildStatus"]
        ph = b.get("currentPhase", "")
        print(f"  [CodeBuild] status={st} phase={ph}", flush=True)
        if st != "IN_PROGRESS":
            assert st == "SUCCEEDED", f"CodeBuild failed: {st}"
            return bid
        time.sleep(15)


def submit_smoke_job(s):
    batch = s.client("batch")
    jid = batch.submit_job(jobName="scrollprize-smoke-test", jobQueue="scrollprize-train-q", jobDefinition="scrollprize-smoke")["jobId"]
    print(f"  [Batch] Submitted smoke job: {jid} (queue=scrollprize-train-q, timeout=20m)", flush=True)
    while True:
        j = batch.describe_jobs(jobs=[jid])["jobs"][0]
        st = j["status"]
        reason = j.get("statusReason", "")
        print(f"  [Batch] job={jid[:8]} status={st} {reason}", flush=True)
        if st in ("SUCCEEDED", "FAILED"):
            log_stream = j.get("container", {}).get("logStreamName")
            if log_stream:
                ev = s.client("logs").get_log_events(logGroupName=LOG_GROUP_BATCH, logStreamName=log_stream, limit=60)["events"]
                print("\n--- CloudWatch Job Logs ---")
                for e in ev:
                    print(e["message"])
            assert st == "SUCCEEDED", f"Smoke job failed: {reason}"
            return jid
        time.sleep(15)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true", help="Create/update S3, ECR, IAM, CodeBuild, and zero-idle Batch resources")
    p.add_argument("--build", action="store_true", help="Upload code/ zip to tmp/ and run CodeBuild -> ECR")
    p.add_argument("--smoke", action="store_true", help="Submit 5-min g6.2xlarge Batch smoke job and stream logs")
    args = p.parse_args()

    if not (args.apply or args.build or args.smoke):
        p.print_help()
        return

    s = sess()
    if args.apply:
        print(f"=== Provisioning scrollprize zero-idle AWS Batch scaffold in {REGION} (acct {ACCOUNT}) ===")
        ensure_bucket(s)
        ecr_uri = ensure_ecr(s)
        ensure_log_group(s, LOG_GROUP_BATCH)
        ensure_log_group(s, LOG_GROUP_CB)
        roles = ensure_iam(s)
        sg_id = ensure_security_group(s)
        ensure_codebuild(s, roles["cb_role"], ecr_uri)
        ensure_batch(s, roles, sg_id, ecr_uri)
        print("=== Provisioning complete (0 running instances, $0/hr idle) ===")
    if args.build:
        build_and_push_image(s)
    if args.smoke:
        submit_smoke_job(s)


if __name__ == "__main__":
    main()
