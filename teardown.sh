"""Tear down the estateofmind project (region from the active AWS profile). Dry run by default.

    python teardown.py                       # shows the plan, deletes nothing
    python teardown.py --execute             # asks you to confirm, then deletes
"""
import os
import sys
import boto3
from botocore.exceptions import ClientError

# --- Session / account settings, derived from the active profile, not hard-coded ---
session = boto3.Session()

# Region: use whatever the active profile has, then env var, then us-east-2 as a default.
REGION = session.region_name or os.environ.get("AWS_DEFAULT_REGION") or "us-east-2"

# Rebuild the session so every client is pinned to the resolved region.
session = boto3.Session(region_name=REGION)

# Account number for this login; never hard-code it.
ACCOUNT_ID = session.client("sts").get_caller_identity()["Account"]

STACK = "estateofmind"
LOG_GROUP = "/aws/lambda/estateofmind-predict"      # normally removed by the stack

# Bucket names use a personal suffix rather than the account id.
BUCKET_SUFFIX = "graywoulfe-1234"
PRIVATE_BUCKET = f"estateofmind-private-{BUCKET_SUFFIX}"
SITE_BUCKET = f"estateofmind-site-{BUCKET_SUFFIX}"

# CloudFormation's auto-created template bucket is named with a random token,
# not the account id, so it can't be derived. Keep the token here; the account
# and region parts are filled in from the session.
TEMPLATE_BUCKET_TOKEN = "1m4oox4lsc89f"
TEMPLATE_BUCKET = f"cf-templates-{TEMPLATE_BUCKET_TOKEN}-{REGION}"

BUCKETS = [PRIVATE_BUCKET, SITE_BUCKET, TEMPLATE_BUCKET]
ROLES = ["estateofmind-lambda-role",
         f"CloudFormationRoleManager-{REGION}-stack"]   # the stack's service role: delete after the stack
ALLOWED = set(BUCKETS + ROLES + [STACK, LOG_GROUP])

execute = "--execute" in sys.argv
keep_site = "--keep-site-bucket" in sys.argv

cfn = session.client("cloudformation")
s3 = session.client("s3")
iam = session.client("iam")
logs = session.client("logs")
lam = session.client("lambda")
apigw = session.client("apigatewayv2")

ident = session.client("sts").get_caller_identity()
print(f"Account {ident['Account']}, region {REGION}")


def guard(name):
    if name not in ALLOWED:
        sys.exit(f"REFUSING: {name} is not on the allow-list")


def not_found(e):
    code = e.response["Error"]["Code"]
    return code in ("404", "NoSuchBucket", "NotFound", "NoSuchEntity",
                    "ResourceNotFoundException") or \
           (code == "ValidationError" and "does not exist" in str(e))


# ---------- existence checks ----------
def stack_status():
    try:
        s = cfn.describe_stacks(StackName=STACK)["Stacks"][0]["StackStatus"]
        return None if s == "DELETE_COMPLETE" else s
    except ClientError as e:
        if not_found(e):
            return None
        raise


def bucket_exists(b):
    try:
        s3.head_bucket(Bucket=b)
        return True
    except ClientError as e:
        if not_found(e):
            return False
        raise


def role_exists(r):
    try:
        iam.get_role(RoleName=r)
        return True
    except ClientError as e:
        if not_found(e):
            return False
        raise


def log_group_exists():
    resp = logs.describe_log_groups(logGroupNamePrefix=LOG_GROUP)
    return any(g["logGroupName"] == LOG_GROUP for g in resp["logGroups"])


def function_exists():
    try:
        lam.get_function(FunctionName="estateofmind-predict")
        return True
    except ClientError as e:
        if not_found(e):
            return False
        raise


def api_exists():
    return any(i["Name"] == "estateofmind-api" for i in apigw.get_apis().get("Items", []))


# ---------- plan ----------
def yn(x):
    return "exists" if x else "gone"


print("\nPLAN (in this order)")
print(f"  1 stack      {STACK}: {stack_status() or 'gone'}")
print(f"               (also removes function, HTTP API, routes, stage, permission, log group)")
for b in BUCKETS:
    print(f"  2 bucket     {b}: {yn(bucket_exists(b))}")
print(f"  3 log group  {LOG_GROUP}: {yn(log_group_exists())}")
for r in ROLES:
    print(f"  4 role       {r}: {yn(role_exists(r))}")
print("\nNever touched: cs446-* budget, PowerUser* / AWSServiceRole* / AccountFullAccessRole roles,")
print("               /aws-glue/* and /aws/lambda/latency-demo log groups, any other bucket.")

if not execute:
    sys.exit("\nDRY RUN ONLY. Run again with --execute to delete.")

if input("\nDownloaded your files and taken screenshots? Type DELETE to continue: ").strip() != "DELETE":
    sys.exit("Stopped. Nothing deleted.")


# ---------- deletes ----------
def delete_stack():
    guard(STACK)
    status = stack_status()
    if status is None:
        print("stack: already gone")
        return
    if status.endswith("_IN_PROGRESS") and status != "DELETE_IN_PROGRESS":
        sys.exit(f"stack is {status}. Wait for it to finish, then rerun.")
    if status != "DELETE_IN_PROGRESS":
        cfn.delete_stack(StackName=STACK)
    print("stack: deleting, waiting for DELETE_COMPLETE ...")
    cfn.get_waiter("stack_delete_complete").wait(
        StackName=STACK, WaiterConfig={"Delay": 10, "MaxAttempts": 90})
    print("stack: DELETE_COMPLETE")


def delete_bucket(b):
    guard(b)
    if not bucket_exists(b):
        print(f"bucket {b}: already gone")
        return
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=b):
        objs = [{"Key": v["Key"], "VersionId": v["VersionId"]}
                for v in page.get("Versions", []) + page.get("DeleteMarkers", [])]
        if objs:
            out = s3.delete_objects(Bucket=b, Delete={"Objects": objs, "Quiet": True})
            if out.get("Errors"):
                raise RuntimeError(f"could not delete some objects: {out['Errors'][:3]}")
    for page in s3.get_paginator("list_multipart_uploads").paginate(Bucket=b):
        for u in page.get("Uploads", []):
            s3.abort_multipart_upload(Bucket=b, Key=u["Key"], UploadId=u["UploadId"])
    if b == SITE_BUCKET and keep_site:
        for fn in (s3.delete_bucket_policy, s3.delete_bucket_website):
            try:
                fn(Bucket=b)
            except ClientError:
                pass
        s3.put_public_access_block(Bucket=b, PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True,
            "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
        print(f"bucket {b}: emptied and locked (kept so the name stays yours)")
        return
    s3.delete_bucket(Bucket=b)
    print(f"bucket {b}: deleted")


def delete_log_group():
    guard(LOG_GROUP)
    if log_group_exists():
        logs.delete_log_group(logGroupName=LOG_GROUP)
        print("log group: deleted (it had survived the stack)")
    else:
        print("log group: already gone")


def delete_role(r):
    guard(r)
    if not role_exists(r):
        print(f"role {r}: already gone")
        return
    for p in iam.list_attached_role_policies(RoleName=r)["AttachedPolicies"]:
        iam.detach_role_policy(RoleName=r, PolicyArn=p["PolicyArn"])
    for n in iam.list_role_policies(RoleName=r)["PolicyNames"]:
        iam.delete_role_policy(RoleName=r, PolicyName=n)
    for ip in iam.list_instance_profiles_for_role(RoleName=r)["InstanceProfiles"]:
        iam.remove_role_from_instance_profile(
            InstanceProfileName=ip["InstanceProfileName"], RoleName=r)
    iam.delete_role(RoleName=r)
    print(f"role {r}: deleted")


print("\nDELETING")
try:
    delete_stack()
except Exception as e:
    # Buckets and roles may still be in use, so stop here.
    sys.exit(f"stack delete failed: {e}\nCheck the Events tab in CloudFormation, "
             f"fix the cause (or use Retry delete > retain resources), then rerun.")

steps = [("bucket " + b, delete_bucket, b) for b in BUCKETS]
steps.append(("log group", delete_log_group, None))
steps += [("role " + r, delete_role, r) for r in ROLES]

failed = []
for label, fn, arg in steps:
    try:
        fn(arg) if arg else fn()
    except Exception as e:
        failed.append(label)
        print(f"{label}: FAILED ({e}). Delete this one by hand.")


# ---------- verify ----------
print("\nVERIFY")
left = []
if stack_status():
    left.append("stack " + STACK)
if function_exists():
    left.append("function estateofmind-predict")
if api_exists():
    left.append("HTTP API estateofmind-api")
for b in BUCKETS:
    if bucket_exists(b) and not (b == SITE_BUCKET and keep_site):
        left.append("bucket " + b)
if log_group_exists():
    left.append("log group " + LOG_GROUP)
for r in ROLES:
    if role_exists(r):
        left.append("role " + r)
print("STILL PRESENT: " + ", ".join(left) if left else "Everything in the plan is gone.")

print("""
BY HAND AFTERWARD
  - Budgets console: remove only your two alerts from the course budget; leave the cs446 budget.
  - Payment Cryptography charge is not from this project; check that console separately.
  - CloudShell: Actions > Delete AWS CloudShell home directory (do this last).
  - Billing: check Cost Explorer again in 1-2 days.
  - Other regions were not checked by this script.""")
sys.exit(1 if (left or failed) else 0)
