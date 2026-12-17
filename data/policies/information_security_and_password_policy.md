# Information Security and Password Policy

**Document ID:** SEC-IT-POL-005  
**Effective Date:** January 1, 2026  
**Owner:** Information Security (InfoSec)

## 1. Password Requirements
- Corporate Single Sign-On (SSO) and workstation passwords must be at least **14 characters long** (passphrases of 4+ random words are strongly encouraged).
- Passwords must not contain the employee's username, real name, company name, or common dictionary patterns, and are checked against known breached-password lists.
- Password reuse across corporate and personal accounts is strictly prohibited. Employees must use the company-provided **1Password Enterprise** password manager.
- Passwords do not expire on a fixed arbitrary schedule unless compromise is suspected, in which case mandatory rotation must occur **within 1 hour** of notification.

## 2. Multi-Factor Authentication (MFA)
- Hardware security keys (FIDO2/WebAuthn) or approved authenticator apps (Okta Verify / Google Authenticator) are **mandatory for all corporate accounts**, including email, SSO, VPN, HR portal, and cloud consoles.
- SMS-based 2FA is disabled for corporate SSO due to SIM-swapping risks.
- If an employee gets a new phone or loses their MFA device, they must contact IT Support and complete live video identity verification with their manager or HR before MFA reset.

## 3. Account Lockout and Screen Security
- After **5 consecutive failed login attempts**, SSO accounts automatically lock for **15 minutes** (or until unlocked by IT Helpdesk).
- Workstations must auto-lock after **5 minutes of inactivity** and employees must manually lock screens (`Win+L` or `Ctrl+Cmd+Q`) whenever stepping away.

## 4. Phishing and Incident Reporting
- Suspected phishing emails, suspicious MFA push prompts ("MFA fatigue"), or unexpected file attachments must be reported immediately using the **"Report Phish"** button or emailed to `security@acmetech.example`.
- Never approve an unexpected MFA push notification. Deny it and reset your password immediately.

## 5. Data Classification and Confidentiality
- Employee personal records (leave balances, salary, SSN, medical notes, home address) are classified as **Confidential / PII**.
- Confidential data must never be pasted into unapproved public AI tools, external personal emails, or unencrypted USB drives.
- Access to employee database records is strictly scoped to the authenticated employee (self-service) or authorized HR personnel on a need-to-know basis.
