# Acme Cloud Corp — Information Security Policy

## 1. Authentication & Passwords
All corporate accounts (Google Workspace, GitHub, AWS, Slack) require Single Sign-On (SSO) via Okta with hardware-backed Multi-Factor Authentication (MFA) using YubiKey or WebAuthn. SMS-based MFA is prohibited.
Passwords for non-SSO local or service accounts must be at least 16 characters long and stored in 1Password.

## 2. Device & Endpoint Security
Company laptops must have full-disk encryption enabled (FileVault on macOS, BitLocker on Windows). Screen auto-lock must be set to 5 minutes or less.
Installing unapproved browser extensions or disabling the corporate EDR agent (CrowdStrike Falcon) is strictly prohibited.

## 3. Data Classification
- **Public:** Marketing materials, public docs, open-source repositories.
- **Internal:** Internal wikis, roadmap slides, non-sensitive Slack channels.
- **Confidential:** Customer PII, financial statements, M&A plans, source code.
- **Restricted:** Production database credentials, private TLS keys, encryption root keys.

Confidential and Restricted data must never be uploaded to unapproved third-party AI tools or personal cloud drives.

## 4. Incident Reporting
Suspected phishing, lost devices, or unauthorized access must be reported within 1 hour to `#sec-incidents` on Slack or by emailing `security@acmecloud.example`.
The Security Operations Center (SOC) triages Severity-1 incidents within 15 minutes, 24/7.
