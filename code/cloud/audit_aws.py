"""Read-only AWS account audit for scrollprize in us-east-2 (zero cost, creates nothing)."""

import argparse
import json

import boto3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", default="agent-workspace")
    p.add_argument("--region", default="us-east-2")
    args = p.parse_args()

    sess = boto3.Session(profile_name=args.profile, region_name=args.region)
    sts = sess.client("sts").get_caller_identity()
    s3 = sess.client("s3")
    buckets = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]

    ecr = sess.client("ecr")
    repos = [r["repositoryName"] for r in ecr.describe_repositories().get("repositories", [])]

    batch = sess.client("batch")
    ces = [c["computeEnvironmentName"] for c in batch.describe_compute_environments().get("computeEnvironments", [])]
    jqs = [q["jobQueueName"] for q in batch.describe_job_queues().get("jobQueues", [])]

    cb = sess.client("codebuild")
    cb_projs = cb.list_projects().get("projects", [])

    ec2 = sess.client("ec2")
    vpcs = [
        {"id": v["VpcId"], "default": v.get("IsDefault", False), "cidr": v["CidrBlock"]}
        for v in ec2.describe_vpcs().get("Vpcs", [])
    ]
    def_vpc = next((v["id"] for v in vpcs if v["default"]), vpcs[0]["id"] if vpcs else None)
    subnets = []
    if def_vpc:
        for s in ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [def_vpc]}]).get("Subnets", []):
            subnets.append({"id": s["SubnetId"], "az": s["AvailabilityZone"], "public": s.get("MapPublicIpOnLaunch", False)})

    sq = sess.client("service-quotas")
    quotas = {}
    for code, label in [
        ("L-DB2E81BA", "On-Demand G and VT vCPUs"),
        ("L-3819A6DF", "All G and VT Spot vCPUs"),
        ("L-417A185B", "On-Demand P vCPUs"),
    ]:
        try:
            q = sq.get_service_quota(ServiceCode="ec2", QuotaCode=code)["Quota"]
            quotas[label] = q["Value"]
        except Exception as e:
            quotas[label] = f"err: {e}"

    out = {
        "account": sts["Account"],
        "region": args.region,
        "buckets": buckets,
        "ecr_repos": repos,
        "batch_compute_envs": ces,
        "batch_job_queues": jqs,
        "codebuild_projects": cb_projs,
        "vpcs": vpcs,
        "default_vpc_subnets": subnets,
        "ec2_quotas": quotas,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
